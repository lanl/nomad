import torch
from mcp_tools.nomad import classify_digit

from mnist.adapter import Digit

response = classify_digit(image=torch.eye(28))
digit = Digit.model_validate(response)

print(f"Digit: {digit.digit}")
print("Logits:")
for d, logit in enumerate(digit.logits):
    print(f"\t{d}: {logit}")
