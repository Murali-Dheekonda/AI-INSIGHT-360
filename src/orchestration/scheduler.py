from prefect.schedules import Cron

from src.orchestration.pipeline import enterprise_pipeline


if __name__ == "__main__":

    enterprise_pipeline.serve(
        name="daily-enterprise-analytics",
        schedules=[
            Cron(
                "0 8 * * *",
                timezone="Europe/London",
            )
        ],
        tags=[
            "ai-insight-360",
            "machine-learning",
            "enterprise-analytics",
        ],
        description="Automated daily AI analytics pipeline",
    )
