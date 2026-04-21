import sys
import json
from model import SmartwatchImputer

def main():
    # Read input JSON from stdin
    raw_input = sys.stdin.read()
    data = json.loads(raw_input)

    model = SmartwatchImputer()
    result = model.impute(data)

    # Print output JSON
    print(json.dumps(result))

if __name__ == "__main__":
    main()
