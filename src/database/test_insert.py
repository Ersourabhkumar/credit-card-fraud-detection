from src.database.db import SessionLocal
from src.database.models import Transaction

db = SessionLocal()

record = Transaction(
    transaction_time=12345,
    amount=500,
    prediction="Fraud",
    fraud_probability=0.98
)

db.add(record)

db.commit()

db.close()

print("Record inserted")