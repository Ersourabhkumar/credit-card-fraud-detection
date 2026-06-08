from sqlalchemy import func
from src.database.models import Transaction


class DashboardService:

    @staticmethod
    def get_dashboard_stats(db):

        total = db.query(
            Transaction
        ).count()

        fraud = (
            db.query(
                Transaction
            )
            .filter(
                Transaction.prediction == "Fraud"
            )
            .count()
        )

        fraud_rate = 0

        if total > 0:
            fraud_rate = round(
                (fraud / total) * 100,
                2
            )

        recent_transactions = (
            db.query(Transaction)
            .order_by(
                Transaction.id.desc()
            )
            .limit(10)
            .all()
        )

        safe = total - fraud

        return {
            "total": total,
            "fraud": fraud,
            "safe": safe,
            "fraud_rate": fraud_rate,
            "recent": recent_transactions
        }