
from fastapi import FastAPI, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, util
from rouge_score import rouge_scorer
import language_tool_python
import re
import yake
import fitz  
import docx   
from PIL import Image
import pytesseract  

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
tool = language_tool_python.LanguageTool("en-US")

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text

def extract_text_from_file(file: UploadFile) -> str:
    ext = file.filename.split(".")[-1].lower()

    if ext == "pdf":
        doc = fitz.open(stream=file.file.read(), filetype="pdf")
        text = " ".join([page.get_text() for page in doc])
        return text

    elif ext == "docx":
        document = docx.Document(file.file)
        text = " ".join([p.text for p in document.paragraphs])
        return text

    elif ext in ["jpg", "jpeg", "png"]:
        image = Image.open(file.file)
        text = pytesseract.image_to_string(image)
        return text

    else:
        return ""


@app.post("/upload")
async def upload_file(file: UploadFile):
    text = extract_text_from_file(file)
    return {"filename": file.filename, "extracted_text": text[:1000]} 


class AnswerPair(BaseModel):
    teacher: str
    student: str

@app.post("/grade")
def grade(pair: AnswerPair):
    teacher = preprocess(pair.teacher)
    student = preprocess(pair.student)

    emb1 = model.encode(teacher, convert_to_tensor=True)
    emb2 = model.encode(student, convert_to_tensor=True)
    sim = float(util.cos_sim(emb1, emb2).item())

    kw_extractor = yake.KeywordExtractor(top=10, stopwords=None)
    keywords = [kw for kw, _ in kw_extractor.extract_keywords(teacher)]
    covered = [kw for kw in keywords if kw in student]
    coverage = len(covered) / len(keywords)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge = scorer.score(teacher, student)["rougeL"].fmeasure

    matches = tool.check(pair.student)
    n_errors = len(matches)
    n_words = len(pair.student.split())
    grammar = max(0, 1 - (n_errors / n_words * 5)) if n_words > 0 else 0

    final_score = (sim * 5) + (coverage * 2) + (rouge * 2) + (grammar * 1)

    return {
        "semantic_similarity": round(sim, 3),
        "keyword_coverage": round(coverage, 3),
        "rougeL": round(rouge, 3),
        "grammar": round(grammar, 3),
        "final_score": round(final_score, 2),
        "keywords_expected": keywords,
        "keywords_covered": covered,
        "keywords_missing": list(set(keywords) - set(covered))
    }
