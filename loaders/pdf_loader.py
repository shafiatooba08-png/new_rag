from pathlib import Path
import pdfplumber
from langchain_core.documents import Document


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
                        "source": str(pdf_file)
                    }
                )
            )

        return documents