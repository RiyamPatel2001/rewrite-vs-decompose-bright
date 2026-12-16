# app/featurization/feature_pipeline_bright.py

import logging
from typing import List, Dict, Any
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QueryReformulator:
    def __init__(self, model_name: str = "google/flan-t5-base"):
        """Initialize query reformulator"""
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def reformulate_query(self, query: str) -> str:
        """
        Reformulate verbose conversational query into concise formal query
        
        IMPROVED: Better prompt to avoid extracting metadata
        """
        # Extract the core question, ignoring examples and constraints
        prompt = f"""Extract the main question from this problem statement, 
ignoring examples, constraints, and output format details:

Problem: {query[:300]}

Main question:"""
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True
        ).to(self.device)
        
        outputs = self.model.generate(
            **inputs,
            max_length=100,
            num_beams=4,
            early_stopping=True
        )
        
        reformulated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Validation: If reformulation is bad, return original
        if len(reformulated) < 10 or not any(word in reformulated.lower() 
                                               for word in ['what', 'how', 'find', 'return', 'calculate', 'given']):
            logger.warning(f"Poor reformulation, using original query")
            reformulated = query[:200]  # Use truncated original
        
        logger.info(f"Original: {query[:100]}...")
        logger.info(f"Reformulated: {reformulated}")
        
        return reformulated
    
# # app/featurization/reformulating_retriever.py
# import logging
# from typing import List, Dict, Any
# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
# import torch

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# class QueryReformulator:
#     def __init__(self, model_name: str = "google/flan-t5-base"):
#         """Initialize query reformulator"""
#         self.tokenizer = AutoTokenizer.from_pretrained(model_name)
#         self.model = AutoModelForSeq2SeqLM.from_pretrained(
#             model_name,
#             torch_dtype=torch.float16,
#             device_map="auto"
#         )
#         self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
#     def reformulate_query(self, query: str) -> str:
#         """
#         Reformulate verbose conversational query into concise formal query
        
#         Args:
#             query: Original verbose query
        
#         Returns:
#             Reformulated concise query
#         """
#         prompt = f"""Convert this verbose question into a concise scientific query using formal terminology:

# Question: {query}

# Concise query:"""
        
#         inputs = self.tokenizer(
#             prompt,
#             return_tensors="pt",
#             max_length=512,
#             truncation=True
#         ).to(self.device)
        
#         outputs = self.model.generate(
#             **inputs,
#             max_length=100,
#             num_beams=4,
#             early_stopping=True,
#             temperature=0.7
#         )
        
#         reformulated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
#         logger.info(f"Original: {query[:100]}...")
#         logger.info(f"Reformulated: {reformulated}")
        
#         return reformulated
    

