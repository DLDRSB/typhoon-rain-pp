# Upload helper commands (run only with tokens configured)

# Hugging Face (requires HF_TOKEN):
#   huggingface-cli login --token $HF_TOKEN
#   huggingface-cli upload DLDRSB/zero-wrf-typhoon-rain data/cubes/ --repo-type dataset
# Kaggle (requires KAGGLE_USERNAME / KAGGLE_KEY):
#   kaggle datasets init -p data/cubes/ && kaggle datasets create -p data/cubes/
# Zenodo (requires ZENODO_TOKEN):
#   curl -H "Authorization: Bearer $ZENODO_TOKEN" \
#        -d @data/publish/zenodo.json \
#        https://zenodo.org/api/deposit/depositions
# Offloading published splits reclaims local disk (keep inventory.csv + qa_summary.json).
