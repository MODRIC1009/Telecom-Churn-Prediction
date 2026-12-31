"""Optional local API. The static app does not transmit customer data."""
import json
import math
from pathlib import Path
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
MODEL = json.loads((ROOT / "lib/model.json").read_text())
MARKET = json.loads((ROOT / "lib/market.json").read_text())
S = MODEL["schema"]
app = FastAPI(title="GulfSignal research API",version="1.0")


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid",allow_inf_nan=False)
    tenure:int=Field(ge=0,le=72)
    MonthlyCharges:float=Field(ge=0,le=120)
    TotalCharges:float=Field(ge=0,le=9000)
    SeniorCitizen:int=Field(ge=0,le=1)
    Dependents:str
    Contract:str
    InternetService:str
    OnlineSecurity:str
    TechSupport:str
    PaymentMethod:str

    @model_validator(mode="after")
    def valid(self):
        for k,options in S["levels"].items():
            if str(getattr(self,k)) not in options:
                raise ValueError("Unsupported category: "+k)
        for v in (self.OnlineSecurity,self.TechSupport):
            if (v=="No internet service") != (self.InternetService=="No"):
                raise ValueError("Inconsistent internet services")
        return self


@app.get("/health")
def health():
    return dict(status="ok",researchOnly=True,markets=len(MARKET["panel"]))


@app.get("/v1/markets/{iso}")
def market(iso:str):
    if iso.upper() not in MARKET["panel"]:
        raise HTTPException(404,"Unknown market")
    return dict(sources=MARKET["sources"],annual=MARKET["panel"][iso.upper()],backtest=MARKET["studies"][iso.upper()])


@app.get("/v1/model")
def report():
    return {k:v for k,v in MODEL.items() if k!="schema"}


@app.post("/v1/score")
def score(customer:Customer,response:Response):
    response.headers["Cache-Control"]="no-store"
    row=customer.model_dump()
    x=[(row[k]-mean)/sd for k,(mean,sd,_) in S["stats"].items()]
    for k,opts in S["levels"].items():
        x.extend(float(str(row[k])==v) for v in opts)
    logit=S["bias"]+sum(w*v for w,v in zip(S["weights"],x,strict=True))
    distances=[sum((v-m)**2 for m,v in zip(center,x,strict=True)) for center in S["centers"]]
    return dict(score=1/(1+math.exp(-logit)),cluster=1+distances.index(min(distances)),researchOnly=True)
