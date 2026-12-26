
import requests

url = "https://himalayas.app/jobs/api/search"

params = {
    "q": "python",
    "country": "IN",
    "seniority": "Entry-level",
    "sort": "recent",
    "page": 1
}

try:
    response = requests.get(
        url,
        params=params,
        timeout=25
    )

    response.raise_for_status()
    data = response.json()

    print("API CONNECTION SUCCESSFUL!")

    print("\nResponse type:", type(data).__name__)

    if isinstance(data, dict):
        print("Response keys:", list(data.keys()))

        jobs = (
            data.get("jobs")
            or data.get("data")
            or data.get("results")
            or []
        )
    elif isinstance(data, list):
        jobs = data
    else:
        jobs = []

    print("\nJobs received:", len(jobs))

    if jobs:
        print("\nFirst job details:")
        first_job = jobs[0]

        for key in [
            "title",
            "companyName",
            "employmentType",
            "seniority",
            "applicationLink"
        ]:
            print(key, ":", first_job.get(key))

    else:
        print("No jobs returned. Check the response structure.")

except requests.exceptions.RequestException as error:
    print("API CONNECTION ERROR:", error)
print("\n========== ALL AVAILABLE JOB FIELDS ==========")

first_job = jobs[0]

for key, value in first_job.items():
    print(f"{key}: {str(value)[:300]}")