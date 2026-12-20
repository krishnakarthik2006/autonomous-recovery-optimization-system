from sqlalchemy import JSON, Column, Float, Integer, String

from .database import Base


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(128), nullable=False)
    status = Column(String(32), nullable=False, default="completed")
    score = Column(Float, nullable=False)
    result = Column(JSON, nullable=False)
