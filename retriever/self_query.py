from langchain_classic.chains.query_constructor.schema import AttributeInfo
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_community.query_constructors.chroma import ChromaTranslator

CATEGORIES = [
    "provident_fund", "medical_claim_form", "medical_benefits",
    "hospital_list", "insurance_exclusions", "discount_list",
    "medical_procedure_list", "medical_emergency", "harassment_policy",
    "holiday_calendar", "travel_form", "iso_policy",
    "employee_handbook", "general"
]

metadata_field_info = [
    AttributeInfo(
        name="category",
        description=f"The document category. One of: {', '.join(CATEGORIES)}",
        type="string",
    ),
]

document_content_description = "Company HR policy and procedure documents"


def build_self_query_retriever(llm, chroma_store, k=5):
    return SelfQueryRetriever.from_llm(
        llm=llm,
        vectorstore=chroma_store.vector_store,
        document_contents=document_content_description,
        metadata_field_info=metadata_field_info,
        structured_query_translator=ChromaTranslator(),
        search_kwargs={"k": k},
    )