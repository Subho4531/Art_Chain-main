
from fastapi import FastAPI, Request
from pydantic import BaseModel
import google.generativeai as genai
import os

GOOGLE_API_KEY = "AIzaSyBufiHWsUNcTq3-g27Pn1BfsvgH-vz3XI8"
genai.configure(api_key=GOOGLE_API_KEY)

app = FastAPI()

class PlagiarismRequest(BaseModel):
    content_type: str
    data: str = None
    reference_data: list[str] = None
    image_name: str = None
    reference_image_names: list[str] = None


@app.post("/check-plagiarism")
async def check_plagiarism(req: PlagiarismRequest):
    try:
        if not req.content_type or not req.data or not req.reference_data:
            return {"status": "error", "message": "Missing required fields"}

        is_same = False
        plagiarism_score = 0.0

        if req.content_type == "text":
            model = genai.GenerativeModel("models/gemini-2.5-pro")
            prompt = f"Compare the following text for similarity.\nInput: {req.data}\nReferences: {req.reference_data}\nReturn a probability score (0-1) for plagiarism."
            response = model.generate_content(prompt)
            try:
                plagiarism_score = float(response.text.strip())
            except:
                plagiarism_score = 0.0
            is_same = plagiarism_score > 0.7
        elif req.content_type == "image":
            model = genai.GenerativeModel("models/gemini-2.5-pro")
            prompt = f"Extract key descriptive words from this image: {req.data}."
            input_words = model.generate_content(prompt).text.strip()
            ref_words = []
            for ref_img in req.reference_data:
                ref_prompt = f"Extract key descriptive words from this image: {ref_img}."
                ref_words.append(model.generate_content(ref_prompt).text.strip())
            compare_prompt = f"Compare these words: '{input_words}' with references: {ref_words}. Return a probability score (0-1) for similarity."
            response = model.generate_content(compare_prompt)
            try:
                plagiarism_score = float(response.text.strip())
            except:
                plagiarism_score = 0.0
            name_match = False
            if req.image_name and req.reference_image_names:
                name_match = any(req.image_name == ref_name for ref_name in req.reference_image_names)
            is_same = plagiarism_score > 0.7 or name_match
        elif req.content_type == "video":
            name_match = any(req.data == ref for ref in req.reference_data)
            is_same = name_match
            plagiarism_score = 1.0 if name_match else 0.0
        else:
            return {"status": "error", "message": "Invalid content type"}

        return {
            "status": "success",
            "content_type": req.content_type,
            "data": req.data,
            "reference_count": len(req.reference_data),
            "is_same": is_same,
            "plagiarism_score": plagiarism_score
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
