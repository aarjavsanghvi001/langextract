import langextract as lx
import textwrap
from langextract import extract
from langextract import data as lxdata

# 1. Define the prompt and extraction rules
prompt = textwrap.dedent("""\
Extract all Protected Health Information (PHI) from the text.
Do not paraphrase. Extract exactly as written.  
Label each PHI entity with its type: patient_name, doctor_name, date, hospital location, clinic location, medical_record_number, phone, email, or other identifiers.  
Provide meaningful attributes where possible (e.g., entity context, type of identifier).  
Do not extract non-PHI text.
""")


# 2. Provide a high-quality example to guide the model
examples = [
    lxdata.ExampleData(
        text="Patient John Smith was seen by Dr. Alice Johnson on 03/12/2024 at City Hospital. His MRN is 123456.",
        extractions=[
            lxdata.Extraction(
                extraction_class="patient_name",
                extraction_text="John Smith",
                attributes={"role": "patient"}
            ),
            lxdata.Extraction(
                extraction_class="doctor_name",
                extraction_text="Dr. Alice Johnson",
                attributes={"role": "provider"}
            ),
            lxdata.Extraction(
                extraction_class="date",
                extraction_text="03/12/2024",
                attributes={"context": "appointment_date"}
            ),
            lxdata.Extraction(
                extraction_class="location",
                extraction_text="City Hospital",
                attributes={"context": "facility"}
            ),
            lxdata.Extraction(
                extraction_class="medical_record_number",
                extraction_text="123456",
                attributes={"context": "MRN"}
            ),
        ]
    ),
    lxdata.ExampleData(
        text="Jane Doe called the clinic on 02/28/2024. Her email is jane.doe@example.com and phone is 555-123-4567.",
        extractions=[
            lxdata.Extraction(
                extraction_class="patient_name",
                extraction_text="Jane Doe",
                attributes={"role": "patient"}
            ),
            lxdata.Extraction(
                extraction_class="date",
                extraction_text="02/28/2024",
                attributes={"context": "call_date"}
            ),
            lxdata.Extraction(
                extraction_class="email",
                extraction_text="jane.doe@example.com",
                attributes={"context": "contact"}
            ),
            lxdata.Extraction(
                extraction_class="phone",
                extraction_text="555-123-4567",
                attributes={"context": "contact"}
            ),
        ]
    )
]


# The input text to be processed
input_text = """
Patient Michael Lee visited Dr. Brian Wong on 01/15/2026 at Riverside Clinic. His MRN is 987654 and email is m.lee@example.com.
"""

result = extract(
    text_or_documents=input_text,
    prompt_description=prompt,
    examples=examples,
    model_id="gemma2:2b",
    model_url="http://localhost:11434",
    fence_output=False,
    use_schema_constraints=False
)

print(result)

deidentified_text = input_text
for e in result.extractions:
    placeholder = f"[{e.extraction_class.upper()}]"
    deidentified_text = deidentified_text.replace(e.extraction_text, placeholder)

print(deidentified_text)