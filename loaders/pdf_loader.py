from pathlib import Path
import pdfplumber
from langchain_core.documents import Document


CATEGORY_RULES = [
    ("provident_fund", ["pf_", "provident_fund"]),
    ("medical_claim_form", ["opd_claim", "ipd_claim"]),
    ("medical_benefits", ["ipd_&_opd_benefits", "benefits_structure"]),
    ("hospital_list", ["hospital_list", "panel_hospital"]),
    ("insurance_exclusions", ["exclusions"]),
    ("discount_list", ["discount_center"]),
    ("medical_procedure_list", ["specialized_investigations", "daycare_procedure"]),
    ("medical_emergency", ["medical_emergencies"]),
    ("harassment_policy", ["harassment_policy"]),
    ("holiday_calendar", ["holiday_calendar"]),
    ("travel_form", ["travel_authorization"]),
    ("iso_policy", ["iso_27001", "iso_9001"]),
    ("employee_handbook", ["handbook"]),
]


def _detect_category(filename: str) -> str:
    name = filename.lower()
    for category, keywords in CATEGORY_RULES:
        if any(kw in name for kw in keywords):
            return category
    return "general"


class PDFLoader:

    def load(self, folder_path: str):

        documents = []
        folder = Path(folder_path)
        pdf_files = list(folder.glob("*.pdf"))

        print(f"Found {len(pdf_files)} PDF files")

        for pdf_file in pdf_files:

            print(f"Loading: {pdf_file.name}")

            text = ""
            with pdfplumber.open(pdf_file) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(pdf_file),
                        "category": _detect_category(pdf_file.name)
                    }
                )
            )

        return documents