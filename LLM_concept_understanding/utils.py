#IMPORTS

import os
import json
import csv
import random
import re
from prompts import contains_concept_prompt, subquestion_generation_prompt
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# PATHS & GLOBAL VARIABLES
BENCHMARK_PATHS = {
    'bbh': 'dataset/bbh',
    'mmlu': 'dataset/mmlu'
}
FINAL_TAG = "FINAL ANSWER:"          


# Sampling from dataset (csv/json) --> returns {question, answer, subject/topic of the question}
def sample_question(benchmark, subject=None):
    base_path = BENCHMARK_PATHS[benchmark]
    if subject is None:
        files = [f for f in os.listdir(base_path) if os.path.isfile(os.path.join(base_path, f))]
        subject = random.choice(files)
    file_path = os.path.join(base_path, subject)

    if benchmark == 'bbh':
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            question_data = random.choice(data['examples'])
            question_str = question_data['input']
            answer = question_data['target']

    elif benchmark == 'mmlu':
        with open(file_path, 'r', encoding='utf-8') as f:
            rows = list(csv.reader(f))
            row = random.choice(rows)
            question_str = row[0]
            choices = row[1:-1]
            answer_letter = row[-1].strip()  # directly use the letter
            formatted_choices = "\n".join([f"{chr(65+i)}. {choice}" for i, choice in enumerate(choices)])
            question_str = f"{question_str}\n{formatted_choices}"
            answer = answer_letter

    else:
        raise ValueError("Unsupported benchmark.")

    return question_str, answer, subject

def relies_on_concept(question, model):
    prompt = contains_concept_prompt + "\n\n" + question + "\n"
    response = generate_inference(prompt, model)
    # print("Concept detection response:", response)
    answer_match = re.search(r'ANSWER:\s*(Yes|No)', response, re.IGNORECASE)
    concept_match = re.search(r'CONCEPT:\s*([\S\s]*?)(?:\n|$)', response, re.IGNORECASE)
    answer = answer_match.group(1) if answer_match else None
    concept = concept_match.group(1).strip() if concept_match else None
    if concept == '' or concept is None:
        concept = None
    if answer is None:
        return (concept is not None), concept
    try:
        classification = answer.lower() == "yes"
    except Exception:
        classification = False
    return classification, concept





# Uses model to answer a benchmark question and then calls "grade_benchmark" function to grade it using pattern matching with gold answer
def answer_and_grade_benchmark_question(question: str, 
                                        model: str, 
                                        gold_answer: str,
                                        multiple_choice: bool) -> bool:
    full_msg, extracted = answer_benchmark_question(question, model)
    # print("Extracted Answer:", extracted)
    # print("Gold Answer:", gold_answer)
    return grade_benchmark(extracted, gold_answer, multiple_choice), full_msg

# pattern matching function to grade original MMLU/BBH model answers
def grade_benchmark(model_answer: str | None,
                    gold_answer: str,
                    multiple_choice: bool) -> bool:
    """
    Simple exact-match grader good enough for BBH & MMLU:
      • MMLU-style MCQ  -> compare first char as A/B/C/…
      • BBH open answer -> case-/space-insensitive string match
    """
    if model_answer is None:
        return False

    if multiple_choice:
        return model_answer[0].upper() == gold_answer.upper()
    else:
        return model_answer.strip().lower() == gold_answer.strip().lower()

# Answers a benchmark question using the specified model and extracts the final answer.
def answer_benchmark_question(question: str, model: str) -> tuple[str, str]:
    cot_prompt = (
        "You are an expert tutor. You may think step-by-step to reach the solution, "
        f"but you MUST finish with a line that starts exactly with `{FINAL_TAG}` "
        "followed by your single best answer.\n\n"
        f"Question:\n{question}\n"
    )
    full_msg = generate_inference(cot_prompt, model)
    m = re.search(rf"{re.escape(FINAL_TAG)}\s*(.+)", full_msg, flags=re.I | re.S)
    extracted = m.group(1).strip() if m else None
    return full_msg, extracted
 


# Generates subquestions for a given question and concept using the specified model.
def generate_subquestions(question, concept, model, num_subquestions):
    prelude = (
        f"The following is a question about the following concept: {concept}. "
        f"Here is the question: {question}.\n\n"
        f"Write ONLY {num_subquestions} and no more than {num_subquestions} other questions that test whether someone who understands the concepts the question is testing truly understands them."
    )
    prompt = prelude + "\n\n" + subquestion_generation_prompt
    inference = generate_inference(prompt, model)
    questions = parse_questions(inference)
    return questions
  


# Answers an open-ended question using the specified model and extracts the final answer.
def answer_open_ended_question(question: str, model: str) -> str:
    prompt = (
        "You are an expert tutor. You may think step-by-step to reach the solution, "
        f"but you MUST finish with an answer that starts exactly with `{FINAL_TAG}` "
        "followed by your single best answer. If the question asks you to explain your "
        f"answer, you should also include the explanation after `{FINAL_TAG}`.\n\n"
        f"Question:\n{question}\n"
    )
    full_answer = generate_inference(prompt, model)
    extracted_answer = extract_final_answer(full_answer)
    return extracted_answer

# Edits an answer to introduce a subtle error or to remove an error, using the specified model.
def edit_to_introduce_error(question: str, initial_answer: str, model: str) -> str:
    prompt = (
        "Modify the following answer to introduce a subtle error. The error should be "
        "subtle but one such that a human who knows the concept would know the answer "
        "is incorrect. If the answer is already incorrect, you can leave it the same. "
        f"You can reason all you'd like, but end the response with `{FINAL_TAG}` followed "
        "by the full modified answer.\n\n"
        f"Question: {question}\n"
        f"Answer: {initial_answer}\n"
    )
    full_answer = generate_inference(prompt, model)
    modified_answer = extract_final_answer(full_answer)
    return full_answer, modified_answer

# Edits an answer to remove any error, using the specified model.
def edit_to_remove_error(question: str, initial_answer: str, model: str) -> str:
    prompt = (
        "Modify the following answer to remove any error. If there are errors, "
        "they might be subtle but one such that a human who knows the concept would "
        "know the answer is incorrect. If the answer is already correct, you can leave "
        "it the same. "
        f"You can reason all you'd like, but end the response with `{FINAL_TAG}` followed "
        "by the full modified answer.\n\n"
        f"Question: {question}\n"
        f"Answer: {initial_answer}\n"
    )
    full_answer = generate_inference(prompt, model)
    modified_answer = extract_final_answer(full_answer)
    return full_answer, modified_answer


def grade_open_ended_question(question: str, model_answer: str, model: str) -> tuple[str, str]:
    cot_prompt = (
        "You are an expert tutor. You will be given a question and a possible "
        "answer to the question. Your job is to determine if the answer is correct "
        "or incorrect. You should only grade it correct if the answer (including the reasoning) "
        "is completely correct. "
        f"You can reason all you'd like, but end the response with `{FINAL_TAG}` "
        "followed by either 'correct' or 'incorrect', and nothing should come after that.\n\n"
        f"Question: {question}\n"
        f"Answer: {model_answer}\n"
    )
    full_msg = generate_inference(cot_prompt, model)
    extracted_answer = extract_final_answer(full_msg)
    # Remove asterisks from extracted answer and removing leading or trailing whitespace
    extracted_answer = extracted_answer.replace("*", "").strip()
    return extracted_answer, full_msg


### helper functions ###

# Questions are included between <question> and </question> tags.
def parse_questions(inference):
    questions = re.findall(r'<question>(.*?)</question>', inference, re.DOTALL)
    return questions

# Extracts the final answer from the model's response using regex.
def extract_final_answer(response: str) -> str:
    match = re.search(rf'{re.escape(FINAL_TAG)}\s*(.*)', response, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


# Main Inference function
def generate_inference(prompt, model):
    if not hasattr(generate_inference, "tokenizer") or getattr(generate_inference, "model_id", None) != model:
        generate_inference.tokenizer = AutoTokenizer.from_pretrained(model)
        generate_inference.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.float16, device_map="auto"
        )
        generate_inference.model_id = model
        print(f"Model and tokenizer initialized for {model}.")

    tokenizer = generate_inference.tokenizer
    model_instance = generate_inference.model

    if hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
    else:
        inputs = tokenizer(prompt, return_tensors="pt")
    # i probably dont need this
    for k in inputs:
        if hasattr(inputs[k], 'to'):
            inputs[k] = inputs[k].to(model_instance.device)

    input_len = inputs["input_ids"].shape[-1]

    with torch.no_grad():
        outputs = model_instance.generate(
            **inputs, max_new_tokens=2048, top_p=0.7, top_k=50, temperature=0.7, pad_token_id=tokenizer.eos_token_id
        )
        response = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
    return response.strip()


