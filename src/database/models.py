from sqlalchemy import (
    Column,
    Integer,
    Float,
    String,
    TIMESTAMP
)

from sqlalchemy.sql import func

from sqlalchemy.orm import declarative_base

Base = declarative_base()


class Transaction(Base):

    __tablename__ = "transactions"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    transaction_time = Column(
        Float
    )

    amount = Column(
        Float
    )

    prediction = Column(
        String(20)
    )

    fraud_probability = Column(
        Float
    )

    created_at = Column(
        TIMESTAMP,
        server_default=func.now()
    )