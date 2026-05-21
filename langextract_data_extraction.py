import langextract as lx
import textwrap
from langextract import extract
from langextract import data as lxdata

# 1. Define the prompt and extraction rules
prompt = textwrap.dedent("""\
Extract all laboratory test information from the text.
Do not paraphrase. Extract exactly as written.  
Label each entity with its type: lab_test, lab_result, lab_units, lab_date, reference_range.  
Provide meaningful attributes where possible (e.g., context, abnormal_flag if indicated).  
Do not extract unrelated text.
""")


# 2. Provide a high-quality example to guide the model
examples = [
    lxdata.ExampleData(
        text="Hemoglobin: 13.5 g/dL (normal range 12-16 g/dL) measured on 01/10/2026.",
        extractions=[
            lxdata.Extraction(
                extraction_class="lab_test",
                extraction_text="Hemoglobin",
                attributes={"context": "blood test"}
            ),
            lxdata.Extraction(
                extraction_class="lab_result",
                extraction_text="13.5",
                attributes={"abnormal_flag": "normal"}
            ),
            lxdata.Extraction(
                extraction_class="lab_units",
                extraction_text="g/dL",
                attributes={"context": "measurement unit"}
            ),
            lxdata.Extraction(
                extraction_class="reference_range",
                extraction_text="12-16 g/dL",
                attributes={"context": "normal range"}
            ),
            lxdata.Extraction(
                extraction_class="lab_date",
                extraction_text="01/10/2026",
                attributes={"context": "test_date"}
            ),
        ]
    ),
    lxdata.ExampleData(
        text="Sodium level was 140 mmol/L on 01/12/2026 (reference: 135-145 mmol/L).",
        extractions=[
            lxdata.Extraction(
                extraction_class="lab_test",
                extraction_text="Sodium",
                attributes={"context": "electrolyte test"}
            ),
            lxdata.Extraction(
                extraction_class="lab_result",
                extraction_text="140",
                attributes={"abnormal_flag": "normal"}
            ),
            lxdata.Extraction(
                extraction_class="lab_units",
                extraction_text="mmol/L",
                attributes={"context": "measurement unit"}
            ),
            lxdata.Extraction(
                extraction_class="reference_range",
                extraction_text="135-145 mmol/L",
                attributes={"context": "normal range"}
            ),
            lxdata.Extraction(
                extraction_class="lab_date",
                extraction_text="01/12/2026",
                attributes={"context": "test_date"}
            ),
        ]
    )
]


# The input text to be processed
input_text = """
Patient John Doe had the following labs: Hemoglobin 14.2 g/dL (12-16 g/dL) on 02/15/2026, WBC 7.8 x10^3/µL (4-11) on 02/15/2026, and Sodium 138 mmol/L (135-145 mmol/L) on 02/15/2026.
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


import json

lab_data = []
for e in result.extractions:
    lab_data.append({
        "extraction_class": e.extraction_class,
        "extraction_text": e.extraction_text,
        "attributes": e.attributes,
        "char_start": e.char_interval.start_pos,
        "char_end": e.char_interval.end_pos,
    })

print(json.dumps(lab_data, indent=2))