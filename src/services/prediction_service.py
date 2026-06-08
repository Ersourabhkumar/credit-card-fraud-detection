from src.database.models import Transaction

class PredictionService:

    @staticmethod
    def save_prediction(
        db,
        transaction_time,
        amount,
        prediction,
        probability
    ):

        record = Transaction(
            transaction_time=transaction_time,
            amount=amount,
            prediction=prediction,
            fraud_probability=probability
        )

        db.add(record)

        db.commit()

        db.refresh(record)

        return record