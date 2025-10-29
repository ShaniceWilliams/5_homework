import pickle
from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel

app = FastAPI(title="LeadScore")

pipeline_path = 'pipeline_v1.bin'
with open(pipeline_path, "rb") as f_in:
    pipeline = pickle.load(f_in)


def predict_single(customer):
    result = pipeline.predict_proba(customer)[0, 1]
    return float(result)

class Customer(BaseModel):
    lead_source: str
    number_of_courses_viewed: int
    annual_income: float

class Response(BaseModel):
    lead_probability: float
    lead: bool


@app.post("/predict", response_model=Response)
def predict(customer:Customer) -> Response:
    prob = predict_single(customer.model_dump())
    return Response(lead_probability=prob,
        lead=bool(prob >= 0.5))  



if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9696)
