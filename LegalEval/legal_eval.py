#!/usr/bin/env python
# coding: utf-8

#!pip install pandas langchain langchain_ollama langchain-text-splitters pydantic ipywidgets IPython

import pandas as pd
import re
from pathlib import Path
from IPython.display import display, Markdown
import numpy as np
import torch
from tqdm.auto import tqdm
import random
from tqdm.auto import tqdm
from pathlib import Path
import json
import hashlib
import base64

SEED = 45344152
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

#settings
DATA_PATH = Path("./kaggle_data")
WORK_PATH = Path("./work")
OUTPUT_PATH = Path("/app/output")

#Text processing
from collections import Counter

SCORE_RE = re.compile(r"[-+]?\d+(?:[\.,]\d+)?")
WORD_RE = re.compile(r"[а-яa-z0-9]{3,}", re.IGNORECASE)

conjugtions = ['и', 'но', 'или', 'что', 'если', 'чтобы']

def clean_text(x: str) -> str:
    x = "" if x is None else str(x)
    x = x.replace("\x00", " ")
    x = re.sub(r"[ \t\r\f\v]+", " ", x)
    x = re.sub(r"\n{3,}", "\n\n", x)
    return x.strip()

def lexical_features(source: str, extracted: str) -> dict:
    s = clean_text(source).lower()
    e = clean_text(extracted).lower()

    stw = [w.lower() for w in WORD_RE.findall(s)]
    counts = Counter(conjugtions)
    total_matches = sum(counts[w] for w in conjugtions)
    conjugtion_ratio = total_matches / len(stw)
    
    sw = set(WORD_RE.findall(s))
    ew = set(WORD_RE.findall(e))
    
    overlap = len(sw & ew) / max(1, len(ew))
    len_ratio = len(e) / max(1, len(s))
    return {
        "source_len": len(s),
        "extracted_len": len(e),
        "len_ratio": len_ratio,
        "word_overlap": overlap,
        "conjugtion_ratio": conjugtion_ratio,
        "empty_extracted": float(len(e) == 0),
    }


from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

tracer = 'phoenix:6006'

if tracer:
    endpoint = f"http://{tracer}/v1/traces"

    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint)))
    trace.set_tracer_provider(tracer_provider)

    # 2. Automatically trace all LangChain executions
    LangChainInstrumentor().instrument()

    print(f"LangChain pipeline is running. View traces at http://{tracer}")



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
import nltk
from nltk.tokenize import sent_tokenize
from langchain_ollama import OllamaEmbeddings

HOST = 'http://ollama:11434'

LLM_MODEL = 'qwen3.6:latest'
#THINKING = True
#LLM_MODEL = 'llama3.2:latest'
THINKING = True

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

#EMBEDDING_MODEL = 'qwen3-embedding:0.6b'
EMBEDDING_MODEL = 'qwen3-embedding:8b'

embedding = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=HOST)

#nltk.download('punkt_tab')

#embedding processing
#from langchain_text_splitters import RecursiveCharacterTextSplitter
from scipy.optimize import linprog
#from bert_score import score
#from moverscore_v2 import get_idf_dict, word_mover_score
#import transformers


class SummaryComparer:
    def __init__(self, model):
        self.embedding = model
         
    def get_embeddings(self, text):
        """Generates an embedding vector for a given text."""
        response = self.embedding.embed_query(text)
        return np.array(response).reshape(1, -1)

    def get_sentence_embeddings(self, text1, text2):
        """Generates an embedding vector for a given text."""        
        sentences1 = sent_tokenize(text1)
        sentences1 = [s.strip() for s in sentences1 if s.strip()]        

        sentences2 = sent_tokenize(text2)
        sentences2 = [s.strip() for s in sentences2 if s.strip()]        

        l1 = len(sentences1)
        l2 = len(sentences2)
        #response = np.array([self.embedding.embed_query(s) for s in sentences])
        response = self.embedding.embed_documents(sentences1 + sentences2)

        r1 = np.array(response[:l1])
        r2 = np.array(response[l1:])

        return r1, r2
    
    def get_all_values(self, hyp : str, ref : str):
        tokens_hyp = self.get_embeddings(hyp) 
        tokens_ref = self.get_embeddings(ref)

        embeddings = self.compare(tokens_hyp, tokens_ref)

        tokens_hyp, tokens_ref = self.get_sentence_embeddings(hyp, ref)
        
        precision, recall, f1_score = self.bert_score(tokens_hyp, tokens_ref)
        distance = self.mover_score(tokens_hyp, tokens_ref)
        
        return np.array([embeddings, precision, recall, f1_score, distance])

    def get_similarity(self, hyp : str, ref : str) -> float:    
        tokens_hyp = self.get_embeddings(hyp) 
        tokens_ref = self.get_embeddings(ref)

        similarity = cosine_similarity(tokens_hyp, tokens_ref)
        
        return similarity[0][0]
    
    def compare(self, tokens_hyp, tokens_ref) -> float:    
        similarity = cosine_similarity(tokens_hyp, tokens_ref)
        
        return similarity[0][0]

    def bert_score(self, tokens_hyp, tokens_ref):
       
        # 2. Normalize the vectors so dot product equals cosine similarity
        tokens_hyp = tokens_hyp / np.linalg.norm(tokens_hyp, axis=1, keepdims=True)
        tokens_ref = tokens_ref / np.linalg.norm(tokens_ref, axis=1, keepdims=True)
        
        # 3. Calculate the Cosine Similarity Matrix
        # Shape will be [len(tokens_hyp), len(tokens_ref)]
        sim_matrix = np.dot(tokens_hyp, tokens_ref.T)
        
        # 4. Calculate Precision (P)
        # For each token in Hypothesis, find the max similarity match in Reference
        max_sim_for_hyp = sim_matrix.max(axis=1)
        precision = max_sim_for_hyp.mean()
        
        # 5. Calculate Recall (R)
        # For each token in Reference, find the max similarity match in Hypothesis
        max_sim_for_ref = sim_matrix.max(axis=0)
        recall = max_sim_for_ref.mean()
        
        # 6. Calculate F1 Score
        if precision + recall == 0:
            return 0.0, 0.0, 0.0
                
        f1_score = 2 * (precision * recall) / (precision + recall)
        
        return precision, recall, f1_score

    def mover_score(self, tokens_hyp, tokens_ref) -> float:        
        num_hyp = len(tokens_hyp)
        num_ref = len(tokens_ref)
        
        # 1. Calculate Cost Matrix (Distance instead of Similarity)
        tokens_hyp = tokens_hyp / np.linalg.norm(tokens_hyp, axis=1, keepdims=True)
        tokens_ref = tokens_ref / np.linalg.norm(tokens_ref, axis=1, keepdims=True)
        sim_matrix = np.dot(tokens_hyp, tokens_ref.T)
        cost_matrix = 1.0 - sim_matrix # 0 cost means identical, 2 means opposites
        
        # 2. Assign "Weights" to each token. 
        # (Official MoverScore uses IDF weights here. We will use uniform weights).
        weight_hyp = np.ones(num_hyp) / num_hyp
        weight_ref = np.ones(num_ref) / num_ref
        
        # 3. Flatten the cost matrix to serve as the objective function for LinProg
        c = cost_matrix.flatten()
        
        # 4. Build the equality constraints for the Optimizer
        # We must ensure that exactly the right amount of "weight" is moved from hyp to ref.
        A_eq = np.zeros((num_hyp + num_ref, num_hyp * num_ref))
        
        # Constraint 1: Sum of flows leaving each hypothesis token equals its weight
        for i in range(num_hyp):
            A_eq[i, i * num_ref : (i + 1) * num_ref] = 1
            
        # Constraint 2: Sum of flows entering each reference token equals its weight
        for j in range(num_ref):
            A_eq[num_hyp + j, j :: num_ref] = 1
            
        b_eq = np.concatenate((weight_hyp, weight_ref))
        
        # 5. Solve the Linear Programming Problem
        # We drop the last constraint row to avoid linear dependency/matrix singularity
        res = linprog(c, A_eq=A_eq[:-1], b_eq=b_eq[:-1], bounds=(0, None), method='highs')
        
        # The optimal objective value is the Earth Mover's Distance
        emd_distance = res.fun
        
        # MoverScore is often expressed as a similarity (1 - distance)
        return 1.0 - emd_distance


#Prompt processing
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
#from langchain_text_splitters import RecursiveCharacterTextSplitter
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
                print (f"Could not extract 'score' from text:\n{text}")
                return RelevanceSchema(analysis="JSON ERROR", score=3)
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
                print (f"Could not extract 'analysis' from text:\n{text}")
                return RelevanceSchema(analysis="JSON ERROR", score=3)
            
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
            return RelevanceSchema(analysis="JSON ERROR", score=3)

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
        #A 4-5 sentence breakdown evaluating how accurately and exclusively the extracted text aligns with the target topic: {BLOCK_NAME}. Assess whether the summary successfully captures all critical legal nuances, conditions, and obligations related to this specific focus area without omitting vital context from the original document. Evaluate whether the text avoids "over-extraction" by strictly excluding unrelated clauses, extraneous legal boilerplate, or out-of-scope topics. Conclude on the overall signal-to-noise ratio, determining if the extraction remains strictly pertinent to the {BLOCK_NAME} and nothing else.
        description="Разбор из 4-5 предложений, оценивающий, насколько точно и исключительно извлеченный текст соответствует целевой теме: {BLOCK_NAME}. Оцените, успешно ли резюме отражает все критические юридические нюансы, условия и обязательства, относящиеся к данной конкретной области, не упуская при этом важный контекст из первоисточника (original document). Оцените, избегает ли текст «избыточного извлечения», строго исключая не относящиеся к делу положения, посторонние юридические формулировки или темы, выходящие за рамки. Сделайте вывод об общем соотношении сигнала и шума, определив, остается ли извлеченная информация строго относящейся к {BLOCK_NAME} и ни к чему больше."
    )
    score: float = Field(
        #A continuous float score from 1.0 to 5.0 indicating the topical precision of the extracted text, where 5.0 means the text is perfectly targeted, capturing the {BLOCK_NAME} comprehensively with zero irrelevant fluff, and 1.0 represents an extraction that entirely misses the core concepts of the {BLOCK_NAME}, is completely off-topic, or is overwhelmingly cluttered with unrelated legal clauses.
        description="Непрерывная оценка (число с плавающей точкой) от 1.0 до 5.0, указывающая на тематическую точность извлеченного текста, где 5.0 означает, что текст идеально нацелен и всесторонне охватывает {BLOCK_NAME} без какой-либо нерелевантной «воды», а 1.0 означает извлечение, которое полностью упускает основные концепции {BLOCK_NAME}, абсолютно не относится к теме или чрезмерно перегружено не связанными с ней юридическими положениями."
    )

class CompletenessSchema(BaseModel):
    analysis: str = Field(
        #A 4-5 sentence comparative breakdown evaluating whether the [Extracted Text] captures all critical information from the [Original Document] pertaining specifically to the {BLOCK_NAME}. Explicitly identify any material omissions, missing conditions, omitted exceptions, or truncated clauses that alter the legal meaning or scope of the {BLOCK_NAME}. State clearly if the summary is fully comprehensive or highlight the specific gaps where source context was left behind.
        description="Сравнительный разбор из 4-5 предложений, оценивающий, охватывает ли [Извлеченный текст] всю критически важную информацию из [Исходный документ], относящуюся конкретно к {BLOCK_NAME}. Явно укажите на любые существенные упущения, недостающие условия, пропущенные исключения или усеченные положения, которые изменяют юридический смысл или область применения {BLOCK_NAME}. Четко укажите, является ли резюме абсолютно исчерпывающим, или выделите конкретные пробелы, где был упущен контекст первоисточника."
    )
    score: float = Field(
        #A continuous float score from 1.0 to 5.0 indicating how comprehensively the extracted text covers the {BLOCK_NAME}. A score of 5.0 means all critical legal nuances and clauses regarding {BLOCK_NAME} are perfectly captured with zero material omissions, while a 1.0 indicates severe gaps, critically missing context, or a complete failure to extract the relevant details present in the original document.
        description="Непрерывная оценка от 1.0 до 5.0, указывающая на то, насколько полно извлеченный текст охватывает {BLOCK_NAME}. Оценка 5.0 означает, что все критические юридические нюансы и положения, касающиеся {BLOCK_NAME}, идеально отражены без единого существенного упущения, тогда как 1.0 указывает на серьезные пробелы, критическую нехватку контекста или полную неспособность извлечь релевантные детали, присутствующие в исходном документе."
    )

class AccuracySchema(BaseModel):
    analysis: str = Field(
        #A 4-5 sentence breakdown evaluating the factual correctness and fidelity of the [Extracted Text] against the [Original Document]. Assess whether the extraction accurately captures all critical legal facts, obligations, and nuances specifically concerning the {BLOCK_NAME}. Identify any material omissions of crucial details, misinterpretations of the source text's legal intent, or the introduction of hallucinated information not present in the original document. Conclude on how reliably the summary reflects the absolute truth of the original text regarding this specific topic.
        description="Разбор из 4-5 предложений, оценивающий фактическую правильность и точность соответствия [Извлеченный текст] по отношению к [Исходный документ]. Оцените, точно ли извлечение передает все критически важные юридические факты, обязательства и нюансы, касающиеся конкретно {BLOCK_NAME}. Выявите любые существенные упущения важнейших деталей, неверные толкования юридического смысла исходного текста или внедрение выдуманной информации (галлюцинаций), отсутствующей в оригинальном документе. Сделайте вывод о том, насколько надежно резюме отражает абсолютную истину оригинального текста в отношении этой конкретной темы."
    )
    score: float = Field(
        #A continuous float score from 1.0 to 5.0 indicating the factual validity of the extracted text, where 5.0 means all details related to the {BLOCK_NAME} are flawlessly captured with zero errors, omissions, or hallucinations, and 1.0 represents a fundamentally flawed extraction containing severe factual misrepresentations, critical missing context, or fabricated information.
        description="Непрерывная оценка от 1.0 до 5.0, указывающая на фактическую достоверность извлеченного текста, где 5.0 означает, что все детали, связанные с {BLOCK_NAME}, переданы безупречно, без единой ошибки, упущения или выдумки, а 1.0 означает фундаментально ошибочное извлечение, содержащее серьезные фактические искажения, критическую нехватку контекста или сфабрикованную информацию."
    )

class ConcisenessSchema(BaseModel):
    analysis: str = Field(
        #A 4-5 sentence breakdown evaluating how efficiently the [Extracted Text] captures the essential information strictly related to the {BLOCK_NAME}. Assess the signal-to-noise ratio by identifying if the summary includes irrelevant legal boilerplate, repeats concepts, or drifts into out-of-scope clauses from the [Original Document]. Evaluate whether every sentence actively contributes to understanding the {BLOCK_NAME}, or if the extraction is bloated with redundant phrasing, excessive preamble, or unnecessary verbatim copy-pasting.
        description="Разбор из 4-5 предложений, оценивающий, насколько эффективно [Извлеченный текст] передает важнейшую информацию, строго относящуюся к {BLOCK_NAME}. Оцените соотношение сигнала и шума, определив, включает ли резюме нерелевантные юридические шаблоны, повторяет ли одни и те же концепции или отклоняется в сторону выходящих за рамки положений из [Исходный документ]. Оцените, вносит ли каждое предложение активный вклад в понимание {BLOCK_NAME}, или же извлечение раздуто из-за избыточных формулировок, чрезмерных преамбул или ненужного дословного копирования."
    )
    score: float = Field(
        #A continuous float score from 1.0 to 5.0 indicating the topical discipline and brevity of the extracted text. A 5.0 means the text is laser-focused on the {BLOCK_NAME} with zero redundancy or irrelevant legal fluff. A 1.0 indicates a severely bloated text degraded by repetitive phrasing, out-of-scope clauses, or uncurated copy-pasting that buries the core {BLOCK_NAME} information.
        description="Непрерывная оценка от 1.0 до 5.0, указывающая на тематическую дисциплину и лаконичность извлеченного текста. Оценка 5.0 означает, что текст предельно сфокусирован на {BLOCK_NAME} без какой-либо избыточности или нерелевантной юридической «воды». 1.0 указывает на сильно раздутый текст, качество которого снижено из-за повторяющихся фраз, выходящих за рамки положений, или неконтролируемого копирования, скрывающего основную информацию о {BLOCK_NAME}."
    )

class ClaritySchema(BaseModel):
    analysis: str = Field(
        # A 4-5 sentence evaluation focusing strictly on how clearly the extracted text articulates the specific legal mechanics of {BLOCK_NAME}. Assess whether the summary logically groups conditions, obligations, and exceptions related to {BLOCK_NAME} so they are instantly distinguishable. Evaluate the conceptual readability: does the text resolve ambiguities (e.g., clear actor-action relationships), avoid tangled run-on sentences, and translate dense legalese into straightforward, parsable logic? Conclude on whether a human or downstream system can fully grasp the rules of {BLOCK_NAME} from the summary alone, without needing to cross-reference the Original Document.
        description="Оценка из 4-5 предложений, строго сфокусированная на том, насколько ясно извлеченный текст формулирует конкретные юридические механизмы {BLOCK_NAME}. Оцените, логично ли в резюме сгруппированы условия, обязательства и исключения, связанные с {BLOCK_NAME}, так, чтобы их можно было мгновенно различить. Оцените концептуальную читабельность: устраняет ли текст неоднозначности (например, четко ли обозначены отношения между субъектом и действием), избегает ли он запутанных длинных предложений и переводит ли сложный юридический жаргон в простую, легко анализируемую логику? Сделайте вывод о том, может ли человек или последующая система полностью понять правила {BLOCK_NAME} исключительно из резюме, без необходимости обращаться за уточнениями к [Исходный документ]."
    )
    score: float = Field(
        # A continuous float score from 1.0 to 5.0 indicating the conceptual clarity and logical organization of the {BLOCK_NAME} extraction. A 5.0 represents a perfectly coherent, unambiguous, and cleanly structured summary where the specific terms of {BLOCK_NAME} are effortless to parse. A 1.0 represents a disjointed, confusing, or heavily convoluted wall of text that obscures how {BLOCK_NAME} actually applies.
        description="Непрерывная оценка от 1.0 до 5.0, указывающая на концептуальную ясность и логическую организацию извлечения для {BLOCK_NAME}. Оценка 5.0 представляет собой идеально связное, недвусмысленное и четко структурированное резюме, в котором конкретные условия {BLOCK_NAME} анализируются без усилий. 1.0 означает бессвязную, запутанную или сильно перегруженную «стену текста», которая скрывает то, как на самом деле применяется {BLOCK_NAME}."
    )

class DefensibilitySchema(BaseModel):
    analysis: str = Field(
        #A 4-5 sentence breakdown evaluating how reliably the extracted text anchors its claims to the [Original Document]. Assess whether the summary explicitly references specific clauses, section numbers, or exact phrasing to support its findings regarding the {BLOCK_NAME}. Evaluate the factual grounding of the information, noting if the text relies on vague paraphrasing or introduces unsupported claims (hallucinations) that would make it difficult for a legal professional to trace the {BLOCK_NAME} details back to the exact location in the source material.
        description="Разбор из 4-5 предложений, оценивающий, насколько надежно извлеченный текст привязывает свои утверждения к [Исходный документ]. Оцените, ссылается ли резюме явно на конкретные пункты, номера разделов или точные формулировки для подтверждения своих выводов относительно {BLOCK_NAME}. Оцените фактическое обоснование информации, отмечая, опирается ли текст на расплывчатый пересказ или вводит неподкрепленные утверждения (галлюцинации), которые усложнят специалисту в области права задачу по отслеживанию деталей, касающихся {BLOCK_NAME}, до их точного местонахождения в исходном материале."
    )
    score: float = Field(
        #A continuous float score from 1.0 to 5.0 indicating the verification readiness and factual anchoring of the extracted text. A score of 5.0 means the extraction is bulletproof—providing precise, explicitly cited, and instantly verifiable ties to the source document for all {BLOCK_NAME} concepts. A 1.0 represents a completely untraceable, vague summary containing unsupported assertions or zero contextual mapping back to the original legal text.
        description="Непрерывная оценка от 1.0 до 5.0, указывающая на готовность к проверке и фактическую привязку извлеченного текста. Оценка 5.0 означает, что извлечение безупречно («пуленепробиваемо») — оно предоставляет точные, явно процитированные и мгновенно проверяемые связи с исходным документом для всех концепций {BLOCK_NAME}. 1.0 означает абсолютно непрослеживаемое, расплывчатое резюме, содержащее неподкрепленные утверждения или полное отсутствие контекстного сопоставления с оригинальным юридическим текстом."
    )
    
class SummaryChain:
    
    def __init__(self, llm):
        self.llm = llm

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

        self.clarity_prompt = ChatPromptTemplate.from_messages([
            ("system", 
             ## Role
             "# Роль\n"
             #You are a senior legal editor and communication specialist specializing in precise document analysis, structural clarity, and professional formatting.
             "Вы — старший юридический редактор и специалист по коммуникациям, специализирующийся на глубоком анализе документов, структурной ясности и профессиональном форматировании.\n\n"
             
             ## Task
             "#Задача\n"
             #You will be provided with an [Extracted Text] summarizing an [Original Document] about {BLOCK_NAME}. Your goal is to evaluate the structural clarity, readability, and formatting of the [Extracted Text] about {BLOCK_NAME}. You are looking to see if the output is well-organized, logically sequenced, easy to parse, and free from convoluted sentences or broken formatting.
             "Вам будет предоставлен [Извлеченный текст], который кратко излагает [Исходный документ] на тему {BLOCK_NAME}. Ваша цель — оценить структурную ясность, читаемость и форматирование материала [Извлеченный текст] о {BLOCK_NAME}. Вам нужно проверить, хорошо ли организован результат, выстроена ли логическая последовательность, легко ли он воспринимается, а также свободен ли он от запутанных предложений и сбоев в форматировании.\n"
             #(Note: Do not evaluate factual accuracy here; focus entirely on how well the information is presented and structured.)
             "(Примечание: Не оценивайте здесь фактическую точность; сосредоточьтесь исключительно на том, насколько хорошо представлена и структурирована информация.)\n\n"
             
             #Assign a continuous score from 1.0 to 5.0 based on the evaluation criteria below.
             "Поставьте оценку от 1.0 до 5.0 (допускаются дробные значения) на основе приведенных ниже критериев.\n\n"
             
             ## Evaluation Criteria (1.0 - 5.0 Scale)
             "#Критерии оценки (шкала от 1.0 до 5.0)\n"
             #- 5.0 (Flawlessly Clear): The [Extracted Text] about {BLOCK_NAME} is exceptionally well-structured and effortless to read. It uses excellent formatting (e.g., clear paragraph breaks, bullet points where appropriate) and highly readable, concise sentences.
             "- 5.0 (Безупречно ясно): Этот [Извлеченный текст] о {BLOCK_NAME} исключительно хорошо структурирован и читается без усилий. В нем используется отличное форматирование (например, четкие разрывы абзацев, маркированные списки там, где это уместно) и предельно понятные, лаконичные предложения.\n"
             #- 4.0 (Generally Clear): The [Extracted Text] about {BLOCK_NAME} is easy to understand and logically organized. It may contain minor formatting inconsistencies or slightly dense legal phrasing, but these do not significantly hinder parsing.
             "- 4.0 (В целом ясно): Этот [Извлеченный текст] о {BLOCK_NAME} легко понять, и он логично организован. Он может содержать незначительные недочеты в форматировании или слегка перегруженные юридические формулировки, но они не сильно мешают восприятию.\n"
             #- 3.0 (Passable but Clunky): The [Extracted Text] about {BLOCK_NAME} is readable but lacks optimal structure. It may rely on overly long paragraphs, convoluted run-on sentences, or awkward transitions that force the reader to re-read sections to grasp the layout.
             "- 3.0 (Приемлемо, но неуклюже): Этот [Извлеченный текст] о {BLOCK_NAME} читаем, но не имеет оптимальной структуры. В нем могут использоваться слишком длинные абзацы, запутанные, бесконечные предложения или неловкие переходы, которые заставляют читателя перечитывать целые разделы, чтобы понять суть.\n"
             #- 2.0 (Hard to Parse): The [Extracted Text] about {BLOCK_NAME} is highly disorganized or poorly formatted. It may look like a "wall of text," lack logical flow, or contain disjointed phrasing that requires significant effort to untangle.
             "- 2.0 (Трудно воспринимать): Этот [Извлеченный текст] о {BLOCK_NAME} сильно дезорганизован или плохо отформатирован. Он может выглядеть как «сплошная стена текста», не иметь логичного повествования или содержать бессвязные фразы, для распутывания которых требуются значительные усилия.\n"
             #- 1.0 (Completely Incomprehensible): The [Extracted Text] about {BLOCK_NAME} is fundamentally unreadable. It suffers from severely broken formatting, nonsensical sentence structures, or structural chaos that completely obscures the flow of information.
             "- 1.0 (Абсолютно непонятно): Этот [Извлеченный текст] о {BLOCK_NAME} совершенно нечитаем. Он страдает от серьезно нарушенного форматирования, бессмысленных структур предложений или структурного хаоса, который полностью скрывает логику подачи информации.\n\n"
             
             ## Constraints & Guidelines
             "# Ограничения и рекомендации\n"
             #- Continuous Scoring: You may use decimals to reflect nuances.
             "- Непрерывная шкала оценки: Вы можете использовать десятичные дроби, чтобы отразить нюансы.\n"
             #- Strict Focus on Presentation: Base your evaluation only on clarity, formatting, syntax, and structural organization. Do not penalize for factual inaccuracies.
             "- Строгий фокус на подаче материала: Основывайте свою оценку только на ясности, форматировании, синтаксисе и структурной организации. Не снижайте баллы за фактические неточности.\n"
             #- Reasoning Step: Before providing the final score, briefly explain your rationale by pointing out specific structural strengths, formatting flaws, run-on sentences, or organizational issues in the [Extracted Text] about {BLOCK_NAME}.
             "- Шаг обоснования: Прежде чем выставить окончательную оценку, кратко объясните свою логику, указав на конкретные структурные сильные стороны, недостатки форматирования, перегруженные предложения или проблемы с организацией, которые содержит [Извлеченный текст] о {BLOCK_NAME}.\n\n"
             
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
        self.clarity_schema = JsonOutputParser(pydantic_object=ClaritySchema)
        self.clarity_prompt.input_variables = ['SOURCE_TEXT', 'EXTRACTED_TEXT', 'BLOCK_NAME']
        self.clarity_prompt.partial_variables = {'format_instructions' : self.clarity_schema.get_format_instructions()}

        self.defensibility_prompt = ChatPromptTemplate.from_messages([
            ("system", 
             ## Role
             "# Роль\n"
             #You are a senior legal consultant specializing in precise document analysis, auditability, and source traceability.
             "Вы — старший юридический консультант, специализирующийся на точном анализе документов, их проверяемости (аудируемости) и прослеживаемости источников.\n\n"
             
             ## Task
             "# Задача\n"
             #You will be provided with two texts: an [Original Document] and an [Extracted Text] about {BLOCK_NAME}. Your goal is to evaluate the defensibility of the [Extracted Text] about {BLOCK_NAME} compared to the [Original Document]. You are evaluating whether every claim, fact, or legal argument in the extraction can be clearly and definitively traced back to a specific location, citation, or clause in the source document.
             "Вам будут предоставлены два текста: [Исходный документ] и [Извлеченный текст] о {BLOCK_NAME}. Ваша цель — оценить обоснованность (доказательность) информации в тексте [Извлеченный текст] о {BLOCK_NAME} по сравнению с текстом [Исходный документ]. Вы оцениваете, может ли каждое утверждение, факт или юридический аргумент в извлеченном тексте быть четко и однозначно прослежен до конкретного места, цитаты или пункта в исходном документе.\n\n"
             
             #Assign a continuous score from 1.0 to 5.0 based on the evaluation criteria below.
             "Поставьте оценку по непрерывной шкале от 1.0 до 5.0 на основе приведенных ниже критериев.\n\n"
             
             ## Evaluation Criteria (1.0 - 5.0 Scale)
             "# Критерии оценки (шкала от 1.0 до 5.0)\n"
             #- 5.0 (Flawlessly Defensible): Every statement in the [Extracted Text] regarding {BLOCK_NAME} is explicitly traceable to specific clauses, citations, or precise locations in the [Original Document]. There is zero ambiguity about exactly where the information originated.
             "- 5.0 (Безупречно обосновано): Каждое утверждение в тексте [Извлеченный текст] относительно {BLOCK_NAME} явно прослеживается до конкретных пунктов, цитат или точных мест в тексте [Исходный документ]. Отсутствует любая двусмысленность относительно того, откуда именно взята информация.\n"
             #- 4.0 (Highly Defensible): The [Extracted Text] regarding {BLOCK_NAME} is well-sourced overall. Most information is highly traceable, though a few minor points may require implicit cross-referencing or synthesizing a few adjacent sentences to locate their origin.
             "- 4.0 (В высокой степени обосновано): Текст [Извлеченный текст] относительно {BLOCK_NAME} в целом хорошо опирается на источники. Большая часть информации легко прослеживается, хотя несколько незначительных моментов могут потребовать неявного перекрестного сопоставления или синтеза нескольких соседних предложений для определения их происхождения.\n"
             #- 3.0 (Partially Defensible): The [Extracted Text] contains several broad statements regarding {BLOCK_NAME} that, while perhaps generally true based on the whole document, lack clear traceability to specific clauses or citations, making it harder to defend the summary in a strict legal audit.
             "- 3.0 (Частично обосновано): Текст [Извлеченный текст] содержит несколько общих заявлений относительно {BLOCK_NAME}, которые, хотя и могут быть в целом верными на основе всего документа, не имеют четкой прослеживаемости до конкретных пунктов или цитат, что затрудняет защиту этого резюме при строгом юридическом аудите.\n"
             #- 2.0 (Poorly Defensible): Significant portions of the [Extracted Text] regarding {BLOCK_NAME} are difficult or impossible to trace directly back to the [Original Document]. It mixes loosely sourced facts with unsupported generalizations or assertions.
             "- 2.0 (Слабо обосновано): Значительные части текста [Извлеченный текст] относительно {BLOCK_NAME} трудно или невозможно напрямую проследить до текста [Исходный документ]. В нем смешиваются факты со слабыми ссылками на источники и неподкрепленные обобщения или утверждения.\n"
             #- 1.0 (Completely Indefensible): The claims in the [Extracted Text] regarding {BLOCK_NAME} cannot be traced back to the [Original Document] at all. The extraction relies on external assumptions, severe hallucinations, or completely untethered legal conclusions.
             "- 1.0 (Абсолютно необосновано): Утверждения в тексте [Извлеченный текст] относительно {BLOCK_NAME} вообще не могут быть прослежены до текста [Исходный документ]. Извлеченный текст опирается на внешние допущения, грубые галлюцинации нейросети или совершенно не связанные с текстом юридические выводы.\n\n"
             
             ## Constraints & Guidelines
             "# Ограничения и правила\n"
             #- Continuous Scoring: You may use decimals to reflect nuances.
             "- Непрерывная шкала оценок: Вы можете использовать десятичные дроби для отражения нюансов.\n"
             #- Strict Grounding: Base your evaluation only on the provided texts. Do not evaluate whether the law itself is correct, only whether the extracted text is traceable to the source document.
             "- Строгая привязка к тексту: Основывайте свою оценку только на предоставленных текстах. Не оценивайте правильность самого закона, а только то, прослеживается ли извлеченный текст до исходного документа.\n"
             #- Reasoning Step: Before providing the final score, briefly explain your rationale by pointing out specific claims in the [Extracted Text] about {BLOCK_NAME} that either have strong, obvious source citations in the [Original Document], or lack clear traceability and origin.
             "- Этап аргументации: Прежде чем выставить итоговую оценку, кратко объясните свою логику, указав на конкретные утверждения в тексте [Извлеченный текст] о {BLOCK_NAME}, которые либо имеют сильные, очевидные ссылки на источники в тексте [Исходный документ], либо не имеют четкой прослеживаемости и ясного происхождения.\n\n"
             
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
        self.defensibility_schema = JsonOutputParser(pydantic_object=DefensibilitySchema)
        self.defensibility_prompt.input_variables = ['SOURCE_TEXT', 'EXTRACTED_TEXT', 'BLOCK_NAME']
        self.defensibility_prompt.partial_variables = {'format_instructions' : self.defensibility_schema.get_format_instructions()}

        self.relevance_chain = self.relevance_prompt | self.llm | BulletproofJSONParser(custom_schema=RelevanceSchema)#.with_retry(stop_after_attempt=10).with_fallbacks(fallbacks=[RunnableLambda(lambda _error_or_input: DEFAULT_OBJECT)])
        self.completeness_chain = self.completeness_prompt | self.llm | BulletproofJSONParser(custom_schema=CompletenessSchema)#.with_retry(stop_after_attempt=10).with_fallbacks(fallbacks=[RunnableLambda(lambda _error_or_input: DEFAULT_OBJECT)])
        self.accuracy_chain = self.accuracy_prompt | self.llm | BulletproofJSONParser(custom_schema=AccuracySchema)#.with_retry(stop_after_attempt=10).with_fallbacks(fallbacks=[RunnableLambda(lambda _error_or_input: DEFAULT_OBJECT)])
        self.conciseness_chain = self.conciseness_prompt | self.llm | BulletproofJSONParser(custom_schema=ConcisenessSchema)#.with_retry(stop_after_attempt=10).with_fallbacks(fallbacks=[RunnableLambda(lambda _error_or_input: DEFAULT_OBJECT)])
        self.clarity_chain = self.clarity_prompt | self.llm | BulletproofJSONParser(custom_schema=ClaritySchema)#.with_retry(stop_after_attempt=10).with_fallbacks(fallbacks=[RunnableLambda(lambda _error_or_input: DEFAULT_OBJECT)])
        self.defensibility_chain = self.defensibility_prompt | self.llm | BulletproofJSONParser(custom_schema=DefensibilitySchema)#.with_retry(stop_after_attempt=10).with_fallbacks(fallbacks=[RunnableLambda(lambda _error_or_input: DEFAULT_OBJECT)])
        
        self.parallel_chain = RunnableParallel(
            relevance=self.relevance_chain,
            completeness=self.completeness_chain,
            accuracy=self.accuracy_chain,
            conciseness=self.conciseness_chain,           
            clarity=self.clarity_chain,           
            defensibility=self.defensibility_chain,           
        )
                 
    def process(self, row):
        return self.parallel_chain.invoke({
             "SOURCE_TEXT": row['source_text'],                 
             "EXTRACTED_TEXT": row['extracted_text'], 
             "BLOCK_NAME": row['block_name']                 
        })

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
        
#Process logic
_version = '_v45'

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
            result = PROCESSOR.load_dict("evaluation" + _version, ID)
            if not result:
                result = chain.process(row)
                result = {k : {'analysis' : result[k].analysis, 'score' : result[k].score} for k in ['relevance', 'completeness', 'accuracy', 'conciseness', 'clarity', 'defensibility']}        
                PROCESSOR.save_dict("evaluation" + _version, ID, result)
            
            self.Features[ID]['relevance'] = np.clip((result['relevance']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['completeness'] = np.clip((result['completeness']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['accuracy'] = np.clip((result['accuracy']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['conciseness'] = np.clip((result['conciseness']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['clarity'] = np.clip((result['clarity']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['defensibility'] = np.clip((result['defensibility']['score'] - 1) / 4, 0, 1)
    
    def ParalellScoreProcess(self, batch_size : int = 16, max_concurrency : int = 4):
        processed_results = {}
        unprocessed_rows = []
        for row in self.rows.iloc:
            ID = row['row_id']
            result = PROCESSOR.load_dict("evaluation" + _version, ID)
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
                    result_dict = {k : {'analysis' : result[k].analysis, 'score' : result[k].score} for k in ['relevance', 'completeness', 'accuracy', 'conciseness', 'clarity', 'defensibility']}        
                    processed_results[ID] = result_dict
                    PROCESSOR.save_dict("evaluation" + _version, ID, result_dict)

                pbar.update(len(rows))

        for ID in processed_results.keys():
            result = processed_results[ID]
            self.Features[ID]['relevance'] = np.clip((result['relevance']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['completeness'] = np.clip((result['completeness']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['accuracy'] = np.clip((result['accuracy']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['conciseness'] = np.clip((result['conciseness']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['clarity'] = np.clip((result['clarity']['score'] - 1) / 4, 0, 1)
            self.Features[ID]['defensibility'] = np.clip((result['defensibility']['score'] - 1) / 4, 0, 1)
            
    def EmbeddingProcess(self):
        for i in tqdm(range(0, self.number_of_elements), ascii=True, desc='Embedding'):
            row = self.rows.iloc[i]
            
            ID = row['row_id']
            
            features = lexical_features(row['source_text'], row['extracted_text'])
            similarity = PROCESSOR.load_embeddings('compare' + _version, ID)
            if similarity is None:
                similarity = comparer.get_all_values(row['source_text'], row['extracted_text']) 
                PROCESSOR.save_embeddings('compare' + _version, ID, similarity)
                
            self.Features[ID]['len_ratio'] = features['len_ratio']
            self.Features[ID]['word_overlap'] = features['word_overlap']
            self.Features[ID]['conjugtion_ratio'] = features['conjugtion_ratio']
            
            self.Features[ID]['embeddings'] = similarity[0]
            self.Features[ID]['precision'] = similarity[1]
            self.Features[ID]['recall'] = similarity[2]
            self.Features[ID]['f1_score'] = similarity[3]
            self.Features[ID]['distance'] = similarity[4]
            
            
    
    def GetDataframe(self):
        return pd.DataFrame(self.Features.values())


#Processing
INPUT_COLUMN_NAMES = ['relevance', 'completeness', 'accuracy', 'conciseness', 'clarity', 'defensibility', 'len_ratio', 'word_overlap', 'conjugtion_ratio', 'embeddings', 'precision', 'recall', 'f1_score', 'distance']
#INPUT_COLUMN_NAMES = ['relevance', 'completeness', 'accuracy', 'conciseness', 'clarity', 'defensibility', 'len_ratio', 'word_overlap', 'embeddings']
OUTPUT_COLUMN_NAMES = ['expert_score_mean']

chain = SummaryChain(llm)
comparer = SummaryComparer(embedding)

# 16, 1 = 12.86s/it
# 16, 2 = 12.86s/it
# 16, 4 = 12.56s/it
# 16, 8 = 12.58s/it
# 16, 16 = 12.44s/it
# 16, 32 = 12.59s/it

# 4, 4 = 10.33s/it
# 4, 16 = 12.07s/it
# 16, 16 = 14.69s/it

batch_size = 16
max_concurrency = 2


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
import matplotlib.pyplot as plt
from scipy.stats import linregress

import pandas as pd
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from scipy.special import logit, expit
from sklearn.inspection import permutation_importance

def safe_logit(y):
    return logit(np.clip(y, 1e-7, 1 - 1e-7))

def Fit_And_Predict(submission_name, train_result, test_result, input_columns, output_columns):
    
    print ()
    print ('---',submission_name,'---')
    
    ### Fit ###
    X_fit = pd.DataFrame(train_result, columns=input_columns)
    y_fit = pd.DataFrame(train_result, columns=output_columns)

    """    
    l1_ratios_to_test = [0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0]
    alphas_to_test = np.logspace(-4, 4, 100) # Tests 100 values from 0.0001 to 10000
    
    elastic_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        #('elasticnet', ElasticNetCV(l1_ratio=l1_ratios_to_test, cv=5, random_state=SEED))
        ('ridge', RidgeCV(alphas=alphas_to_test, cv=5))
    ])
    
    regression_model = TransformedTargetRegressor(
        regressor=elastic_pipeline,
        func=safe_logit,
        inverse_func=expit,
        check_inverse=False
    )
    """
    regression_model = RandomForestRegressor(n_estimators=1000, max_depth=12, random_state=42)

    # 4. Fit the model and predict
    regression_model.fit(X_fit, y_fit.squeeze())

    importances = regression_model.feature_importances_
    feature_imp_df = pd.DataFrame({'Feature': input_columns, 'Importance': importances})
    
    feature_imp_df = feature_imp_df.sort_values(by='Importance', ascending=False)

    print ('--- feature importance ---')
    print(feature_imp_df)

    #result = permutation_importance(regression_model, X_test, y_test, n_repeats=10, random_state=42)
    #print ('--- importance mean ---')
    #print (result.importances_mean)
    """
    # 6. Print the results nicely
    fitted_elastic_net = regression_model.regressor_.named_steps['ridge']
    coefficients = fitted_elastic_net.coef_
    intercept = fitted_elastic_net.intercept_
    #best_l1_ratio = fitted_elastic_net.l1_ratio_
        
    #print(f"Optimal L1 Ratio chosen: {best_l1_ratio} (1.0 = Pure Lasso, 0.0 = Pure Ridge)")
    print(f"Intercept: {intercept:.4f} (Base output when all scaled features are average)")
    for name, weight in zip(input_columns, coefficients):
        print(f"{name}: {weight:.4f}")
    """
    ### Display ###
    x_df = train_result[input_columns]
    
    x = np.clip(regression_model.predict(x_df) * 4 + 1, 1, 5)
    y = np.clip(train_result[output_columns].squeeze() * 4 + 1, 1, 5)
    # 1. Calculate Covariance
    # np.cov returns a 2x2 matrix; the covariance of x and y is at index [0, 1]
   
    covariance = np.cov(x, y)[0, 1]
    
    # 2. Calculate Linear Function (y = mx + c)
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    
    print(f"Covariance: {covariance:.4f}")
    print(f"Linear Function: y = {slope:.4f}x + {intercept:.4f}")
    print(f"Error: {std_err:.4f}")
    
    # 3. Plotting
    plt.figure(figsize=(8, 6))
    plt.scatter(x, y, label='Data Points', color='blue', alpha=0.6)
    plt.plot(x, slope * x + intercept, color='red', label=f'Fit: y={slope:.2f}x + {intercept:.2f}')
    plt.title(f'Relationship (Covariance: {covariance:.2f})')
    plt.xlabel('X Array')
    plt.ylabel('Y Array')
    plt.legend()
    plt.grid(True)
    plt.show()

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
Fit_And_Predict("Embeddings" + _version, train_result, test_result, ['embeddings'], ['expert_score_mean'])
Fit_And_Predict("Embeddings_with_text_features" + _version, train_result, test_result, ['len_ratio', 'word_overlap', 'conjugtion_ratio',  'embeddings'], ['expert_score_mean'])
Fit_And_Predict("Final" + _version, train_result, test_result, ['relevance', 'completeness', 'accuracy', 'conciseness', 'len_ratio', 'word_overlap', 'conjugtion_ratio', 'embeddings'], ['expert_score_mean'])

Fit_And_Predict("Extra_Final" + _version, train_result, test_result, ['relevance', 'completeness', 'accuracy', 'conciseness', 'clarity','defensibility', 'len_ratio', 'word_overlap', 'conjugtion_ratio', 'embeddings'], ['expert_score_mean'])

Fit_And_Predict("New_Embeddings" + _version, train_result, test_result, ['embeddings', 'precision', 'recall', 'f1_score', 'distance'], ['expert_score_mean'])
Fit_And_Predict("New_Embeddings_with_text_features" + _version, train_result, test_result, ['len_ratio', 'word_overlap', 'conjugtion_ratio', 'embeddings', 'precision', 'recall', 'f1_score', 'distance'], ['expert_score_mean'])
Fit_And_Predict("New_Final" + _version, train_result, test_result, ['relevance', 'completeness', 'accuracy', 'conciseness','clarity','defensibility', 'len_ratio', 'word_overlap', 'conjugtion_ratio', 'embeddings', 'precision', 'recall', 'f1_score', 'distance'], ['expert_score_mean'])

