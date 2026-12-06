from pathlib import Path
import re


def test_balance_contract_checks_composite_key_not_individual_dimensions():
    schema = (Path(__file__).resolve().parents[1] / 'models/staging/schema.yml').read_text()
    model = schema.split('  - name: stg_balanco_energia_subsistema\n', 1)[1].split('\n  - name:', 1)[0]
    assert not re.search(r'^      - unique:', model, re.MULTILINE)
    assert re.search(r'dbt_utils\.unique_combination_of_columns:\s*\n\s*arguments:\s*\n\s*combination_of_columns:\s*\[ID_SUBSISTEMA, DIN_INSTANTE\]', model)
