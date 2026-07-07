#!/usr/bin/env python
# coding: utf-8

#!pip install pandas langchain langchain_ollama langchain-text-splitters pydantic ipywidgets IPython

import pandas as pd
import re
from pathlib import Path
from IPython.display import display, Markdown
import numpy as np

from tqdm.auto import tqdm
import random
from tqdm.auto import tqdm

import json
import hashlib
import base64

SEED = 1
random.seed(SEED)
np.random.seed(SEED)

#settings
DATA_PATH = Path("./kaggle_data")
WORK_PATH = Path("./work")
OUTPUT_PATH = Path("/app/output")

#Text processing
SCORE_RE = re.compile(r"[-+]?\d+(?:[\.,]\d+)?")
WORD_RE = re.compile(r"[а-яa-z0-9]{3,}", re.IGNORECASE)


def clean_text(x: str) -> str:
    x = "" if x is None else str(x)
    x = x.replace("\x00", " ")
    x = re.sub(r"[ \t\r\f\v]+", " ", x)
    x = re.sub(r"\n{3,}", "\n\n", x)
    return x.strip()

def lexical_features(source: str, extracted: str) -> dict:
    s = clean_text(source).lower()
    e = clean_text(extracted).lower()
    sw = set(WORD_RE.findall(s))
    ew = set(WORD_RE.findall(e))

    overlap = len(sw & ew) / max(1, len(ew))
    len_ratio = len(e) / max(1, len(s))
    return {
        "source_len": len(s),
        "extracted_len": len(e),
        "len_ratio": len_ratio,
        "word_overlap": overlap,
        "empty_extracted": float(len(e) == 0),
    }


#Data reading
def read_csv(csv_path : str, column_types : dict) -> pd.DataFrame:
    """
    Reads a CSV file into a pandas DataFrame and enforces data types.
    """
    return pd.read_csv(csv_path, dtype=column_types, usecols=column_types.keys())

TRAIN_DATA = read_csv(
    DATA_PATH / "train.csv", 
    {
        "row_id": str,
        "id_sud_resh": str,
        "block_name": str,
        "extracted_text": str,
        "source_text": str,
        "expert_score_mean": float
    }
)

TEST_DATA = read_csv(
    DATA_PATH / "test.csv", 
         {
            "row_id": str,
            "id_sud_resh": str,
            "block_name": str,
            "extracted_text": str,
            "source_text": str
         }
)

# LLM Models
from langchain_ollama import ChatOllama
import ollama
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from langchain_ollama import OllamaEmbeddings

HOST = 'http://ollama:11434'

LLM_MODEL = 'qwen3.6:latest'
THINKING = False

# 2. Load it into llama.cpp
llm = ChatOllama(model=LLM_MODEL, base_url=HOST, reasoning=THINKING,
        format="json",
        temperature=0.0,
        min_p=0.9,
        top_p=0.1,
        top_k=1,
        presence_penalty=0,
        repeat_penalty=1.0,
        extra_params={
            "think": THINKING, 
            "hidethinking": not THINKING            
        })


EMBEDDING_MODEL = 'qwen3-embedding:8b'

embedding = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=HOST)

#Prompt processing
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnableParallel
from langgraph.graph import StateGraph, START, END

from pydantic import BaseModel, Field
from typing import List, TypedDict

from typing import Any
import re

from langchain_core.output_parsers import BaseOutputParser

class BulletproofJSONParser(BaseOutputParser):
    custom_schema: Any 

    def parse(self, text: str) -> Any:
        # Step 1: Try standard JSON parsing with dirtyjson first
        try:
            import dirtyjson
            
            # Look for a json-like block
            match = re.search(r'\{.*\}', text, re.DOTALL)
            clean_json_string = match.group(0) if match else text
            
            # Fix missing commas between properties
            clean_json_string = re.sub(
                r'("|\d+(?:\.\d+)?)\s*\n\s*(")', 
                r'\1,\n\2', 
                clean_json_string
            )
            
            parsed_dict = dirtyjson.loads(clean_json_string)
            return self.custom_schema(**dict(parsed_dict))
            
        except Exception:
            # Step 2: Fallback to Deep Recovery Mode (Regex-based extraction)
            # This completely ignores structural syntax errors, unclosed quotes, and missing brackets!
            return self._deep_recover(text)

    def _deep_recover(self, text: str) -> Any:
        try:
            # 1. Extract the score value
            # Matches score, "score", 'score' with or without quotes, and pulls the float/int
            float_pattern = r"[-+]?\d*\.\d+|[-+]?\d+"
            score_matches = re.findall(r'"?score"?\s*:\s*([-+]?\d*\.\d+|[-+]?\d+)', text, re.IGNORECASE)
            if not score_matches:                
                print ("Could not extract 'score' from text.")
                return RelevanceSchema(analysis="JSON ERROR", score=1)
            last_score_str = score_matches[-1]
            float_match = re.search(float_pattern, last_score_str, re.IGNORECASE)
            if float_match:
                score_val = float(float_match.group(0))  # Fixed: Added .group(0) to convert to float
                
            # 2. Extract the raw analysis block
            # Grabs everything between 'analysis' and 'score'
            analysis_match = re.search(
                r'"?analysis"?\s*:\s*(.*?)(?=\s*"?score"?\s*:)', 
                text, 
                re.DOTALL | re.IGNORECASE
            )
            if not analysis_match:
                print ("Could not extract 'analysis' from text.")
                return RelevanceSchema(analysis="JSON ERROR", score=1)
            
            raw_analysis = analysis_match.group(1).strip()
            
            # 3. Clean and normalize the extracted analysis content into a List[str]
            analysis_list = self._parse_analysis_block(raw_analysis)
            
            # 4. Instantiate and return the validated Pydantic schema
            return self.custom_schema(analysis='\n'.join(analysis_list), score=score_val)
            
        except Exception as e:
            print(
                f"Both standard parsing and Deep Recovery failed.\n"
                f"LLM Raw Output:\n{text}\n"
                f"Parsing Error: {e}"
            )
            return RelevanceSchema(analysis="JSON ERROR", score=1)

    def _parse_analysis_block(self, block: str) -> List[str]:
        # Strip trailing JSON characters, commas, and whitespace
        block = block.rstrip(', \n\r\t}]')
        
        # Case A: It was generated as a JSON array (starts with [)
        if block.startswith('['):
            block = block[1:].strip()
            # Extract all quoted items inside the bracket
            strings = re.findall(r'["\'](.*?)["\']', block)
            if strings:
                return [s.strip() for s in strings if s.strip()]
            
            # If quotes were completely omitted inside the array, split by comma or newline
            fallback_items = [item.strip() for item in re.split(r',|\n', block) if item.strip()]
            return fallback_items
        
        # Case B: It was generated as a plain string (strip leading/trailing garbage quotes)
        if block.startswith('"') or block.startswith("'"):
            block = block[1:]
        if block.endswith('"') or block.endswith("'"):
            block = block[:-1]
            
        return [block.strip()]


class RelevanceSchema(BaseModel):
    analysis: str = Field(
        #A 4-5 sentence breakdown of how directly the extracted text addresses the target subject, explicitly identifying any out-of-scope tangents, unrelated legal arguments, or entirely off-topic information included in the text.
        description="Краткое описание (4-5 предложений) того, насколько непосредственно извлеченный текст относится к целевой теме, с явным указанием любых отступлений от темы, несвязанных юридических аргументов или совершенно не относящейся к теме информации, включенной в текст."
    )
    score: float = Field(
        #A continuous float score from 1.0 to 5.0 indicating the alignment and relevance of the extracted text, where 5.0 is laser-focused on the target subject and 1.0 is completely irrelevant.
        description="Непрерывная оценка с плавающей запятой от 1.0 до 5.0, указывающая на соответствие и релевантность извлеченного текста, где 5.0 означает максимальную релевантность целевой теме, а 1.0 — полную нерелевантность."
    )

class CompletenessSchema(BaseModel):
    analysis: str = Field(
        #A 4-5 sentence breakdown of specific critical, major, or minor facts, legal elements, secondary clauses, or contextual details omitted from the extracted text when compared to the original document.
        description="Подробный анализ (4-5 предложений) конкретных важных, основных или второстепенных фактов, правовых элементов, второстепенных положений или контекстных деталей, опущенных в извлеченном тексте по сравнению с оригинальным документом."
    )
    score: float = Field(
        #A continuous float score from 1.0 to 5.0 indicating the completeness of the extracted text, where 5.0 means a perfect extraction with no omissions and 1.0 means no valid information was captured.
        description="Показатель полноты извлеченного текста, выраженный непрерывным числом от 1.0 до 5.0, где 5.0 означает идеальное извлечение без пропусков, а 1.0 означает отсутствие достоверной информации."
    )

class AccuracySchema(BaseModel):
    analysis: str = Field(
        #A 4-5 sentence breakdown of any factual errors, logical contradictions, misattributions, hallucinations, or corrupted characters present in the extracted text when cross-referenced with the original document.
        description="Приведите краткий (4-5 предложений) разбор любых фактических ошибок, логических противоречий, неверных приписываний, галлюцинаций или искаженных символов, присутствующих в извлеченном тексте, при сопоставлении с оригинальным документом."
    )
    score: float = Field(
        #A continuous float score from 1.0 to 5.0 indicating the factual and logical accuracy of the extracted text, where 5.0 is flawlessly accurate and 1.0 represents completely invalid, contradictory, or corrupted text.
        description="Непрерывная оценка с плавающей запятой от 1.0 до 5.0, указывающая на фактическую и логическую точность извлеченного текста, где 5.0 означает безупречную точность, а 1.0 — полностью неверный, противоречивый или искаженный текст."
    )

class ConcisenessSchema(BaseModel):
    analysis: str = Field(
        #A 4-5 sentence breakdown of any unnecessary boilerplate, standard court headers, repetitive legal conclusions, or over-extracted paragraphs that pad the text and obscure the core information.
        description="Краткий обзор (4-5 предложений) всех ненужных шаблонных фраз, стандартных заголовков судебных документов, повторяющихся юридических заключений или чрезмерно вырванных из контекста абзацев, которые раздувают текст и заслоняют основную информацию."
    )
    score: float = Field(
        #A continuous float score from 1.0 to 5.0 indicating the conciseness of the extracted text, where 5.0 is tightly edited with absolutely no wasted words and 1.0 is overwhelmingly composed of noise or boilerplate.
        description="Непрерывная оценка с плавающей запятой от 1.0 до 5.0, указывающая на краткость извлеченного текста, где 5.0 означает тщательную редактуру без каких-либо лишних слов, а 1.0 — преобладание шума или шаблонного текста."
    )
    
class SummaryChain:
    
    def __init__(self, llm):
        self.llm = llm

        self.text_splitter = RecursiveCharacterTextSplitter(
                # The order dictates priority: Paragraph -> Newline -> Sentence -> Space/Word -> Character
                separators=["\n\n", "\n", ". ", "? ", "! ", ", ", " ", ""],
                chunk_size=4096,      # Maximum size of each chunk
                chunk_overlap=410,    # Number of overlapping characters between chunks
                length_function=len,
                is_separator_regex=False
            )

        self.relevance_prompt = ChatPromptTemplate.from_messages([
            ("system", 
             ## Role
             "# Роль\n"
             #You are a senior legal Quality Assurance Auditor & Contextual Analyst specializing in precise document analysis, semantic verification, and alignment synthesis.
             "Вы — старший аудитор по контролю качества в юридической сфере и контекстуальный аналитик, специализирующийся на точном анализе документов, семантической проверке и синтезе согласованности.\n\n"
             
             ## Task
             "# Задача\n"
             #You will be provided with two texts: an [Original Document] and an [Extracted Text] intended to capture information about **{BLOCK_NAME}**. Your goal is to evaluate how relevant and targeted the [Extracted Text] is to the specific subject of **{BLOCK_NAME}**.
             "Вам будут предоставлены два текста: [Исходный документ] и [Извлеченный текст], предназначенный для сбора информации о **{BLOCK_NAME}**. Ваша цель — оценить, насколько релевантен и целенаправлен [Извлеченный текст] по отношению к конкретной теме **{BLOCK_NAME}**.\n\n"
             
             #Assign a continuous score from 1.0 to 5.0 based on the evaluation criteria below.
             "Присвойте оценку по непрерывной шкале от 1.0 до 5.0 на основе приведенных ниже критериев.\n\n"
             
             ## Evaluation Criteria (1.0 - 5.0 Scale)
             "# Критерии оценки (шкала 1.0 - 5.0)\n"
             #- **5.0 (Laser-focused):** The [Extracted Text] is exclusively and directly about **{BLOCK_NAME}**. Every sentence contributes to understanding this specific focus.
             "- **5.0 (Максимально точная направленность):** [Извлеченный текст] посвящен исключительно и непосредственно **{BLOCK_NAME}**. Каждое предложение способствует пониманию этой конкретной темы.\n"
             #- **4.0 (Generally relevant):** The [Extracted Text] is clearly about **{BLOCK_NAME}**, but includes minor tangents or slightly broader legal context that is only somewhat related.
             "- **4.0 (В целом релевантно):** [Извлеченный текст] явно относится к **{BLOCK_NAME}**, но включает незначительные отступления или чуть более широкий юридический контекст, который связан с темой лишь отчасти.\n"
             #- **3.0 (Weakly relevant):** The [Extracted Text] is only tangentially related to **{BLOCK_NAME}**. It touches on the subject but drifts significantly into other legal arguments or factual issues.
             "- **3.0 (Слабо релевантно):** [Извлеченный текст] лишь косвенно связан с **{BLOCK_NAME}**. Он затрагивает тему, но в значительной степени уходит в другие юридические аргументы или фактические вопросы.\n"
             #- **2.0 (Poorly aligned):** The [Extracted Text] barely touches on **{BLOCK_NAME}**, focusing almost entirely on unrelated aspects of the [Original Document].
             "- **2.0 (Плохое соответствие):** [Извлеченный текст] едва затрагивает **{BLOCK_NAME}**, почти полностью сосредотачиваясь на не относящихся к делу аспектах, которые содержит [Исходный документ].\n"
             #- **1.0 (Irrelevant):** The [Extracted Text] has absolutely nothing to do with **{BLOCK_NAME}** or is completely out of scope.
             "- **1.0 (Нерелевантно):** [Извлеченный текст] не имеет абсолютно ничего общего с **{BLOCK_NAME}** или полностью выходит за рамки темы.\n\n"
             
             ## Constraints & Guidelines
             "# Ограничения и правила\n"
             #1. **Continuous Scoring:** You may use decimals to reflect nuances.
             "- **Непрерывная шкала оценок:** Вы можете использовать десятичные дроби для отражения нюансов.\n"
             #2. **Strict Grounding:** Base your evaluation *only* on the provided texts.
             "- **Строгая привязка к тексту:** Основывайте свою оценку только на предоставленных текстах.\n"
             #3. **Reasoning Step:** Before providing the final score, briefly explain your rationale by identifying how directly the text addresses **{BLOCK_NAME}** and noting any out-of-scope tangents.
             "- **Шаг обоснования:** Прежде чем выставить итоговую оценку, кратко объясните свою логику, определив, насколько прямо текст относится к **{BLOCK_NAME}**, и отметив любые отступления, выходящие за рамки темы.\n\n"

             ## Output Format
             "# Формат вывода\n\n"
             #Do NOT include any conversational introduction, explanation, or markdown formatting blocks.
             "НЕ следует включать в текст вводные фразы, пояснения или блоки форматирования Markdown."
             #"You must respond strictly with a valid JSON object matching this format:\n{format_instructions}
             "В ответ необходимо предоставить строго допустимый JSON-объект, соответствующий следующему формату:\n{format_instructions}"               
            ),
            ("human",
             #[Original Document]:
             "[Исходный документ]:\n\n"
             #<Insert Original Text Here>
             "{SOURCE_TEXT}\n\n"
             
             #[Extracted Text]:
             "[Извлеченный текст]:\n\n"
             #<Insert Extracted Text Here>
             "{EXTRACTED_TEXT}\n\n"
            )               
        ])
        self.relevance_schema = JsonOutputParser(pydantic_object=RelevanceSchema)
        self.relevance_prompt.input_variables = ['SOURCE_TEXT', 'EXTRACTED_TEXT', 'BLOCK_NAME']
        self.relevance_prompt.partial_variables = {'format_instructions' : self.relevance_schema.get_format_instructions()}
            

        self.completeness_prompt = ChatPromptTemplate.from_messages([
            ("system", 
            ## Role
             "# Роль\n"
             #You are a senior legal Quality Assurance Auditor & Contextual Analyst specializing in precise document analysis, semantic verification, and alignment synthesis.
             "Вы — старший аудитор по контролю качества в юридической сфере и контекстный аналитик, специализирующийся на точном анализе документов, семантической верификации и синтезе согласованности данных.\n\n"
             
             ## Task
             "# Задача\n"
             #You will be provided with two texts: an [Original Document] and an [Extracted Text] about **{BLOCK_NAME}**. Your goal is to evaluate how completely the [Extracted Text] represents the information about **{BLOCK_NAME}** found in the [Original Document], looking specifically for gaps or omissions.
             "Вам будут предоставлены два текста: [Исходный документ] и [Извлеченный текст] на тему **{BLOCK_NAME}**. Ваша цель — оценить, насколько полно [Извлеченный текст] отражает информацию о **{BLOCK_NAME}**, содержащуюся в тексте [Исходный документ], обращая особое внимание на пробелы или упущения.\n\n"
             
             #Assign a continuous score from 1.0 to 5.0 based on the evaluation criteria below.
             "Выставьте оценку по шкале от 1.0 до 5.0 на основе приведенных ниже критериев.\n\n"
             
             ## Evaluation Criteria (1.0 - 5.0 Scale)
             "# Критерии оценки (шкала 1.0 - 5.0)\n"
             #- **5.0 (Perfectly Complete):** The [Extracted Text] contains all crucial, critical, and foundational information about **{BLOCK_NAME}** from the [Original Document] with no meaningful omissions.
             "- **5.0 (Идеально полно):** [Извлеченный текст] содержит всю ключевую, критически важную и фундаментальную информацию о **{BLOCK_NAME}** из текста [Исходный документ] без каких-либо значимых упущений.\n"
             #- **4.0 (Minor Gaps):** The [Extracted Text] contains most of the information about **{BLOCK_NAME}** but misses some minor details, secondary clauses, or context.
             "- **4.0 (Незначительные пробелы):** [Извлеченный текст] содержит большую часть информации о **{BLOCK_NAME}**, но упускает некоторые мелкие детали, второстепенные положения или контекст.\n"
             #- **3.0 (Noticeable Gaps):** The [Extracted Text] is missing major, essential information about **{BLOCK_NAME}** from the original text (e.g., missing a prong of a legal test or a key factual finding).
             "- **3.0 (Заметные пробелы):** В тексте [Извлеченный текст] отсутствует важная, существенная информация о **{BLOCK_NAME}** из оригинального текста (например, пропущен элемент юридического критерия или ключевой фактический вывод).\n"
             #- **2.0 (Significant Gaps):** The [Extracted Text] is missing almost all relevant information about **{BLOCK_NAME}**, capturing only fragments or incomplete thoughts.
             "- **2.0 (Значительные пробелы):** В тексте [Извлеченный текст] отсутствует почти вся релевантная информация о **{BLOCK_NAME}**, зафиксированы лишь фрагменты или незаконченные мысли.\n"
             #- **1.0 (Empty/Invalid):** The [Extracted Text] captures no valid information about **{BLOCK_NAME}** from the source.
             "- **1.0 (Пусто/Некорректно):** [Извлеченный текст] не содержит никакой достоверной информации о **{BLOCK_NAME}** из источника.\n\n"
             
             ## Constraints & Guidelines
             "# Ограничения и правила\n"
             #1. **Continuous Scoring:** You may use decimals to reflect nuances.
             "- **Непрерывная шкала оценок:** Вы можете использовать десятичные дроби для отражения нюансов.\n"
             #2. **Strict Grounding:** Base your evaluation *only* on the provided texts.
             "- **Строгая привязка к тексту:** Основывайте свою оценку исключительно на предоставленных текстах.\n"
             #3. **Reasoning Step:** Before providing the final score, briefly explain your rationale by identifying what crucial or minor information in [Extracted Text] about **{BLOCK_NAME}** compared to the [Original Document].
             "- **Этап аргументации:** Перед выставлением итоговой оценки кратко объясните свою логику, указав, какая ключевая или второстепенная информация о **{BLOCK_NAME}** содержится или отсутствует в тексте [Извлеченный текст] по сравнению с текстом [Исходный документ].\n\n"
             
            ## Output Format
            "# Формат вывода\n\n"
            #Do NOT include any conversational introduction, explanation, or markdown formatting blocks.
            "НЕ следует включать в текст вводные фразы, пояснения или блоки форматирования Markdown."
             #"You must respond strictly with a valid JSON object matching this format:\n{format_instructions}
            "В ответ необходимо предоставить строго допустимый JSON-объект, соответствующий следующему формату:\n{format_instructions}"               
            ),
            ("human",
             #[Original Document]:
            "[Исходный документ]:\n\n"
            #<Insert Original Text Here>
            "{SOURCE_TEXT}\n\n"
            
            #[Extracted Text]:
            "[Извлеченный текст]:\n\n"
            #<Insert Extracted Text Here>
            "{EXTRACTED_TEXT}\n\n"
            )               
        ])
        self.completeness_schema = JsonOutputParser(pydantic_object=CompletenessSchema)
        self.completeness_prompt.input_variables = ['SOURCE_TEXT', 'EXTRACTED_TEXT', 'BLOCK_NAME']
        self.completeness_prompt.partial_variables = {'format_instructions' : self.completeness_schema.get_format_instructions()}
           

        self.accuracy_prompt = ChatPromptTemplate.from_messages([
            ("system",             
            ## Role
             "#Роль\n"
             #You are a senior legal consultant specializing in precise document analysis, semantic verification, and alignment synthesis.
             "Вы — ведущий юридический консультант, специализирующийся на точном анализе документов, семантической верификации и сопоставительном анализе.\n\n"
             
             ## Task
             "#Задача\n"
             #You will be provided with two texts: an [Original Document] and an [Extracted Text] about **{BLOCK_NAME}**. Your goal is to evaluate the factual and logical accuracy of the [Extracted Text] about **{BLOCK_NAME}** compared to the [Original Document]. You are looking for errors, contradictions, hallucinations, or corrupted text.
             "Вам будут предоставлены два текста: [Исходный документ] и [Извлеченный текст] касательно **{BLOCK_NAME}**. Ваша цель — оценить фактическую и логическую точность текста [Извлеченный текст] касательно **{BLOCK_NAME}** по сравнению с текстом [Исходный документ]. Вы должны искать ошибки, противоречия, галлюцинации или поврежденный текст.\n\n"
             
             #Assign a continuous score from 1.0 to 5.0 based on the evaluation criteria below.
             "Присвойте оценку по непрерывной шкале от 1.0 до 5.0 на основе приведенных ниже критериев оценки.\n\n"
             
             ## Evaluation Criteria (1.0 - 5.0 Scale)
             "#Критерии оценки (Шкала от 1.0 до 5.0)\n"
             #- **5.0 (Flawlessly Accurate):** The [Extracted Text] is completely factually accurate and perfectly reflects the meaning, logic, and rulings about **{BLOCK_NAME}** of the [Original Document].
             "- **5.0 (Безупречная точность):** [Извлеченный текст] является полностью фактически точным и идеально отражает смысл, логику и правовые решения касательно **{BLOCK_NAME}** из текста [Исходный документ].\n"
             #- **4.0 (Generally Correct):** The [Extracted Text] is accurate overall but contains very minor errors about **{BLOCK_NAME}** (e.g., a slight typo that does not change the legal meaning).
             "- **4.0 (В целом верно):** [Извлеченный текст] в целом точен, но содержит очень незначительные ошибки касательно **{BLOCK_NAME}** (например, легкую опечатку, которая не меняет юридического смысла).\n"
             #- **3.0 (Partially Correct):** The [Extracted Text] contains noticeable factual errors, misattributions, or slightly twists the legal logic about **{BLOCK_NAME}** of the [Original Document].
             "- **3.0 (Частично верно):** [Извлеченный текст] содержит заметные фактические ошибки, неверные атрибуции или слегка искажает юридическую логику касательно **{BLOCK_NAME}** из текста [Исходный документ].\n"
             #- **2.0 (Severe Errors):** The [Extracted Text] contains significant substantive errors, reverses the legal logic about **{BLOCK_NAME}** (e.g., saying a motion was granted when it was denied), or introduces hallucinations.
             "- **2.0 (Серьезные ошибки):** [Извлеченный текст] содержит значительные смысловые ошибки, переворачивает юридическую логику касательно **{BLOCK_NAME}** (например, утверждает, что ходатайство было удовлетворено, хотя оно было отклонено) или содержит галлюцинации.\n"
             #- **1.0 (Completely Invalid):** The [Extracted Text] completely contradicts the [Original Document] or consists of corrupted, unreadable characters about **{BLOCK_NAME}**.
             "- **1.0 (Полностью недействительно):** [Извлеченный текст] абсолютно противоречит тексту [Исходный документ] или состоит из поврежденных, нечитаемых символов касательно **{BLOCK_NAME}**.\n\n"
             
             ## Constraints & Guidelines
             "# Ограничения и правила\n"
             #1. **Continuous Scoring:** You may use decimals to reflect nuances.
             "- **Непрерывная шкала оценки:** Вы можете использовать десятичные дроби для отражения нюансов.\n"
             #2. **Strict Grounding:** Base your evaluation *only* on the provided texts.
             "- **Строгая привязка к тексту:** Основывайте свою оценку исключительно на предоставленных текстах.\n"
             #3. **Reasoning Step:** Before providing the final score, briefly explain your rationale by pointing out any specific factual errors, contradictions, or corrupted text in [Extracted Text] about **{BLOCK_NAME}** compared to the [Original Document].
             "- **Этап обоснования:** Прежде чем выставить итоговую оценку, кратко объясните свою логику, указав на любые конкретные фактические ошибки, противоречия или поврежденный текст в блоке [Извлеченный текст] касательно **{BLOCK_NAME}** по сравнению с блоком [Исходный документ].\n\n"
             
             ## Output Format
             "# Формат вывода\n\n"
             #Do NOT include any conversational introduction, explanation, or markdown formatting blocks.
             "НЕ следует включать в текст вводные фразы, пояснения или блоки форматирования Markdown."
             #"You must respond strictly with a valid JSON object matching this format:\n{format_instructions}
             "В ответ необходимо предоставить строго допустимый JSON-объект, соответствующий следующему формату:\n{format_instructions}"               
            ),
            ("human",
             #[Original Document]:
             "[Исходный документ]:\n\n"
             #<Insert Original Text Here>
             "{SOURCE_TEXT}\n\n"
            
             #[Extracted Text]:
             "[Извлеченный текст]:\n\n"
             #<Insert Extracted Text Here>
             "{EXTRACTED_TEXT}\n\n"
            )               
        ])
        self.accuracy_schema = JsonOutputParser(pydantic_object=AccuracySchema)
        self.accuracy_prompt.input_variables = ['SOURCE_TEXT', 'EXTRACTED_TEXT', 'BLOCK_NAME']
        self.accuracy_prompt.partial_variables = {'format_instructions' : self.accuracy_schema.get_format_instructions()}
           
        self.conciseness_prompt = ChatPromptTemplate.from_messages([
            ("system", 
             ## Role
             "# Роль\n"
             #You are a senior legal Quality Assurance Auditor & Contextual Analyst specializing in precise document analysis, semantic verification, and alignment synthesis.
             "Вы — старший юридический аудитор по контролю качества и контекстуальный аналитик, специализирующийся на точном анализе документов, семантической верификации и комплексной проверке соответствия.\n\n"
             
             ## Task
             "# Задача\n"
             #You will be provided with two texts: an [Original Document] and an [Extracted Text] about **{BLOCK_NAME}**. Your goal is to evaluate the conciseness of the [Extracted Text]. You are looking for unnecessary noise, boilerplate text, redundancy, or over-extraction.
             "Вам будут предоставлены два текста: [Исходный документ] и [Извлеченный текст] о **{BLOCK_NAME}**. Ваша цель — оценить лаконичность текста [Извлеченный текст]. Вы должны выявить ненужный информационный шум, шаблонные фразы, избыточность или чрезмерное извлечение данных.\n\n"
             
             #Assign a continuous score from 1.0 to 5.0 based on the evaluation criteria below.
             "Присвойте оценку по непрерывной шкале от 1.0 до 5.0 на основе приведенных ниже критериев оценки.\n\n"
             
             ## Evaluation Criteria (1.0 - 5.0 Scale)
             "# Критерии оценки (шкала от 1.0 до 5.0)\n"
             #- **5.0 (Perfectly Concise):** The [Extracted Text] is tightly edited. It contains only what is necessary to understand {BLOCK_NAME} with absolutely no wasted words, boilerplate, or repetition.
             "- **5.0 (Идеально лаконично):** [Извлеченный текст] тщательно отредактирован. Он содержит только то, что необходимо для понимания **{BLOCK_NAME}**, без единого лишнего слова, стандартных формулировок или повторений.\n"
             #- **4.0 (Minor Noise):** The [Extracted Text] is mostly concise but includes a small amount of unnecessary formatting, standard court headers, or minor repetitive phrasing.
             "- **4.0 (Незначительный шум):** [Извлеченный текст] в основном лаконичен, но включает небольшое количество ненужного форматирования, стандартных судебных заголовков или незначительных повторяющихся фраз.\n"
             #- **3.0 (Noticeable Redundancy):** The [Extracted Text] includes highly redundant text, repeats the same legal conclusion multiple times unnecessarily, or includes a moderate amount of irrelevant boilerplate.
             "- **3.0 (Заметная избыточность):** [Извлеченный текст] включает крайне избыточный текст, без необходимости повторяет одно и то же юридическое заключение несколько раз или содержит умеренное количество нерелевантных шаблонных формулировок.\n"
             #- **2.0 (Over-extracted):** The [Extracted Text] grabs far more text than needed, burying the core information about **{BLOCK_NAME}** in paragraphs of useless procedural history or unrelated noise.
             "- **2.0 (Чрезмерное извлечение):** [Извлеченный текст] захватывает гораздо больше текста, чем нужно, скрывая основную информацию о **{BLOCK_NAME}** в абзацах бесполезной процессуальной истории или не относящегося к делу шума.\n"
             #- **1.0 (Complete Noise):** The [Extracted Text] is overwhelmingly composed of boilerplate, page numbers, footnotes, or repeated junk text, making the actual legal extraction hard to find.
             "- **1.0 (Сплошной шум):** [Извлеченный текст] почти полностью состоит из шаблонных фраз, номеров страниц, сносок или повторяющегося мусорного текста, из-за чего суть юридического извлечения крайне трудно найти.\n\n"
             
             ## Constraints & Guidelines
             "Ограничения и рекомендации\n"
             #1. **Continuous Scoring:** You may use decimals to reflect nuances.
             "- **Непрерывная шкала оценок:** Вы можете использовать десятичные дроби для отражения нюансов.\n"
             #2. **Strict Grounding:** Base your evaluation *only* on the provided texts.
             "- **Строгая опора на текст:** Основывайте свою оценку исключительно на предоставленных текстах.\n"
             #3. **Reasoning Step:** Before providing the final score, briefly explain your rationale by identifying any redundant phrases, unnecessary boilerplate, or instances of over-extraction.
             "- **Шаг аргументации:** Прежде чем выставить итоговую оценку, кратко объясните свою логику, указав на любые избыточные фразы, ненужные шаблонные формулировки или случаи чрезмерного извлечения текста.\n\n"
             
             ## Output Format
             "# Формат вывода\n\n"
             #Do NOT include any conversational introduction, explanation, or markdown formatting blocks.
             "НЕ следует включать в текст вводные фразы, пояснения или блоки форматирования Markdown."
             #"You must respond strictly with a valid JSON object matching this format:\n{format_instructions}
             "В ответ необходимо предоставить строго допустимый JSON-объект, соответствующий следующему формату:\n{format_instructions}"               
            ),
            ("human",
             #[Original Document]:
            "[Исходный документ]:\n\n"
            #<Insert Original Text Here>
            "{SOURCE_TEXT}\n\n"
            
            #[Extracted Text]:
            "[Извлеченный текст]:\n\n"
            #<Insert Extracted Text Here>
            "{EXTRACTED_TEXT}\n\n"
            )               
        ])
        self.conciseness_schema = JsonOutputParser(pydantic_object=ConcisenessSchema)
        self.conciseness_prompt.input_variables = ['SOURCE_TEXT', 'EXTRACTED_TEXT', 'BLOCK_NAME']
        self.conciseness_prompt.partial_variables = {'format_instructions' : self.conciseness_schema.get_format_instructions()}

        
        self.relevance_chain = self.relevance_prompt | self.llm | BulletproofJSONParser(custom_schema=RelevanceSchema)#.with_retry(stop_after_attempt=10).with_fallbacks(fallbacks=[RunnableLambda(lambda _error_or_input: DEFAULT_OBJECT)])

        self.completeness_chain = self.completeness_prompt | self.llm | BulletproofJSONParser(custom_schema=CompletenessSchema)#.with_retry(stop_after_attempt=10).with_fallbacks(fallbacks=[RunnableLambda(lambda _error_or_input: DEFAULT_OBJECT)])

        self.accuracy_chain = self.accuracy_prompt | self.llm | BulletproofJSONParser(custom_schema=AccuracySchema)#.with_retry(stop_after_attempt=10).with_fallbacks(fallbacks=[RunnableLambda(lambda _error_or_input: DEFAULT_OBJECT)])

        self.conciseness_chain = self.conciseness_prompt | self.llm | BulletproofJSONParser(custom_schema=ConcisenessSchema)#.with_retry(stop_after_attempt=10).with_fallbacks(fallbacks=[RunnableLambda(lambda _error_or_input: DEFAULT_OBJECT)])
        
        self.parallel_chain = RunnableParallel(
            relevance=self.relevance_chain,
            completeness=self.completeness_chain,
            accuracy=self.accuracy_chain,
            conciseness=self.conciseness_chain,           
        )

    def process(self, ID : str, BLOCK_NAME : str, SOURCE_TEXT : str, EXTRACTED_TEXT : str):        
        result = load_dict("evaluation", ID)
        if not result:        
            chunks = self.text_splitter.split_text(SOURCE_TEXT)

            result = self.parallel_chain.invoke({
                 "SOURCE_TEXT": SOURCE_TEXT,                 
                 "EXTRACTED_TEXT": EXTRACTED_TEXT, 
                 "BLOCK_NAME": BLOCK_NAME                 
            })

            result = {k : {'analysis' : result[k].analysis, 'score' : result[k].score} for k in ['relevance', 'completeness', 'accuracy', 'conciseness']}

            save_dict("evaluation", ID, result)

        return result

    def batch_process(self, rows, max_concurrency: int = 5):        
        batch_inputs = [{
            "SOURCE_TEXT": row["source_text"],
            "EXTRACTED_TEXT": row["extracted_text"],
            "BLOCK_NAME": row["block_name"]
        } for row in rows]

        batch_results = self.parallel_chain.batch(
            batch_inputs, 
            config={"max_concurrency": max_concurrency}
        )

        return batch_results
        
#Embeddings processing
class SummaryComparer:
    def __init__(self, model):
        self.embedding = model

        self.text_splitter = RecursiveCharacterTextSplitter(
                # The order dictates priority: Paragraph -> Newline -> Sentence -> Space/Word -> Character
                separators=["\n\n", "\n", ". ", "? ", "! ", ", ", " ", ""],
                chunk_size=4096,      # Maximum size of each chunk
                chunk_overlap=410,    # Number of overlapping characters between chunks
                length_function=len,
                is_separator_regex=False
            )

    def get_embedding(self, text):
        """Generates an embedding vector for a given text."""
        response = self.embedding.embed_query(text)
        return np.array(response).reshape(1, -1)

    def compare(self, ID : str, text1 : str, text2 : str) -> float:
        # 2. Get embeddings

        similarity = load_embeddings('compare', ID)
        if not similarity:
            vec1 = self.get_embedding(text1)
            vec2 = self.get_embedding(text2)
            similarity = cosine_similarity(vec1, vec2)
            save_embeddings('compare', ID, similarity)

        return similarity[0][0]

    def split_compare(self, ID : str, original : str, summary : str) -> float:
        similarity = load_embeddings('split_compare', ID)
        if not similarity:
            chunks = self.text_splitter.split_text(original)
            results = []
            for chunk in chunks:    
                vec1 = self.get_embedding(chunk)
                vec2 = self.get_embedding(summary)

                results.append(cosine_similarity(vec1, vec2)[0][0])
            similarity = [max(results)]
            save_embeddings('split_compare', ID, similarity)

        return similarity[0]

#Process logic
class PROCESSOR:

    def __init__(self, rows, train_set):
        self.rows = rows
        self.number_of_elements = len(rows.index)
        self.train_set = train_set
        self.Features = {r['row_id']:{} for r in rows.iloc}

        for row in self.rows.iloc:
            ID = row['row_id']
            self.Features[ID]['row_id'] = ID
            if self.train_set:
                self.Features[ID]['expert_score_mean'] = np.clip((row['expert_score_mean'] - 1) / 4, 0, 1)
    
    def save_dict(path, ID, data):
        filename = hashlib.md5(ID.encode()).hexdigest()
        work_path = Path(WORK_PATH / path)
        file_path = Path(WORK_PATH / path / filename)
        Path(work_path).mkdir(parents=True, exist_ok=True)
        
        with open(file_path, "w") as f:
            json.dump(data, f, indent=4)

    def load_dict(path, ID):
        filename = hashlib.md5(ID.encode()).hexdigest()
        file_path = Path(WORK_PATH / path / filename)
        if file_path.is_file():
            with open(file_path, "r") as f:
                return json.load(f)
        else:
            return None
    
    def save_embeddings(path, ID, data):
        filename = hashlib.md5(ID.encode()).hexdigest()
        work_path = Path(WORK_PATH / path)
        file_path = Path(WORK_PATH / path / filename)
        Path(work_path).mkdir(parents=True, exist_ok=True)
        
        raw_bytes = data.tobytes()
        array_string = base64.b64encode(raw_bytes).decode("utf-8")
        base64_data = {'embeddings': array_string, 'shape': list(data.shape)}
        
        with open(file_path, "w") as f:
            json.dump(base64_data, f, indent=4)
    
    def load_embeddings(path, ID):
        filename = hashlib.md5(ID.encode()).hexdigest()
        file_path = Path(WORK_PATH / path / filename)
        if file_path.is_file():
            with open(file_path, "r") as f:
                base64_data = json.load(f)
                shape = tuple(base64_data['shape'])
                
                decoded_bytes = base64.b64decode(base64_data['embeddings'].encode("utf-8"))
                data = np.frombuffer(decoded_bytes, dtype=np.float64).reshape(shape)            
                return data
        else:
            return None
            
    def ScoreProcess(self):
        
        for i in tqdm(range(0, self.number_of_elements), ascii=True, desc='Evaluate'):
            row = self.rows.iloc[i]
            ID = row['row_id']
            result = PROCESSOR.load_dict("evaluation", ID)
            if not result:      
                result = chain.process(row)
                result = {k : {'analysis' : result[k].analysis, 'score' : result[k].score} for k in ['relevance', 'completeness', 'accuracy', 'conciseness']}        
                PROCESSOR.save_dict("evaluation", ID, result)
            
            self.Features[ID]['relevance'] = np.clip((result['relevance']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['completeness'] = np.clip((result['completeness']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['accuracy'] = np.clip((result['accuracy']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['conciseness'] = np.clip((result['conciseness']['score'] - 1) / 4, 0, 1)
    
    def ParalellScoreProcess(self, batch_size : int = 16, max_concurrency : int = 4):
        processed_results = {}
        unprocessed_rows = []
        for row in self.rows.iloc:
            ID = row['row_id']
            result = PROCESSOR.load_dict("evaluation", ID)
            if result:   
                processed_results[ID] = result
            else:
                unprocessed_rows.append(row)
        
        n = len(unprocessed_rows)
        with tqdm(total=n, ascii=True, desc='Evaluate') as pbar:       
            for i in range(0, n, batch_size):
                rows = unprocessed_rows[i:i + batch_size]
                
                results = chain.batch_process(rows, max_concurrency)
    
                for row, result in zip(rows, results):       
                    ID = row['row_id']
                    result_dict = {k : {'analysis' : result[k].analysis, 'score' : result[k].score} for k in ['relevance', 'completeness', 'accuracy', 'conciseness']}        
                    processed_results[ID] = result_dict
                    PROCESSOR.save_dict("evaluation", ID, result_dict)

                pbar.update(len(rows))

        for ID in processed_results.keys():
            result = processed_results[ID]
            self.Features[ID]['relevance'] = np.clip((result['relevance']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['completeness'] = np.clip((result['completeness']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['accuracy'] = np.clip((result['accuracy']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['conciseness'] = np.clip((result['conciseness']['score'] - 1) / 4, 0, 1)
            
    def EmbeddingProcess(self):
        for i in tqdm(range(0, self.number_of_elements), ascii=True, desc='Embedding'):
            row = self.rows.iloc[i]
            
            ID = row['row_id']
            
            features = lexical_features(row['source_text'], row['extracted_text'])
            similarity = comparer.compare(ID, row['source_text'], row['extracted_text']) 
            
            self.Features[ID]['len_ratio'] = features['len_ratio']
            self.Features[ID]['word_overlap'] = features['word_overlap']
            self.Features[ID]['similarity'] = similarity
    
    def GetDataframe(self):
        return pd.DataFrame(self.Features.values())


#Processing
chain = SummaryChain(llm)
comparer = SummaryComparer(embedding)


INPUT_COLUMN_NAMES = ['relevance', 'completeness', 'accuracy', 'conciseness', 'len_ratio', 'word_overlap', 'similarity']
OUTPUT_COLUMN_NAMES = ['expert_score_mean']

#Train Data
train_processor = PROCESSOR(TRAIN_DATA, True)

train_processor.ScoreProcess()
train_processor.EmbeddingProcess()

train_result = train_processor.GetDataframe()


#Test Data
test_processor = PROCESSOR(TEST_DATA, False)

test_processor.ScoreProcess()
test_processor.EmbeddingProcess()

test_result = test_processor.GetDataframe()

#Fitting and Submission
import numpy as np
from scipy.stats import linregress

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from scipy.special import logit, expit

def safe_logit(y):
    return logit(np.clip(y, 1e-7, 1 - 1e-7))

def Fit_And_Predict(submission_name, train_result, test_result, input_columns, output_columns):

    print ()
    print ('---',submission_name,'---')

    ### Fit ###
    X_fit = pd.DataFrame(train_result, columns=input_columns)
    y_fit = pd.DataFrame(train_result, columns=output_columns)
    
    regression_model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)

    regression_model.fit(X_fit, y_fit.squeeze())
    
    ### Submission ###
    X = pd.DataFrame(test_result, columns=input_columns)
    y = np.clip(regression_model.predict(X) * 4 + 1, 1, 5)

    submission = pd.DataFrame(test_result, columns=['row_id'])    
    submission['predicted_score'] = y

    out_path = OUTPUT_PATH / (submission_name + "_submission.csv")

    print(submission.shape)
    print(submission.head())
    print(submission["predicted_score"].describe())

    submission.to_csv(out_path, index=False)


#Fitting and comparing features
Fit_And_Predict("Embeddings", train_result, test_result, ['similarity'], ['expert_score_mean'])
Fit_And_Predict("Embeddings_with_text_features", train_result, test_result, ['len_ratio', 'word_overlap', 'similarity'], ['expert_score_mean'])
Fit_And_Predict("Final", train_result, test_result, ['relevance', 'completeness', 'accuracy', 'conciseness', 'len_ratio', 'word_overlap', 'similarity'], ['expert_score_mean'])

