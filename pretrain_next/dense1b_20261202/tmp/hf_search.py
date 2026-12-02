from huggingface_hub import HfApi
api = HfApi()
for q in ['openstax', 'oercommons', 'open textbook', 'textbook']:
    try:
        r = list(api.list_datasets(search=q, limit=25, sort='downloads'))
        print(f'## search "{q}":', [(d.id, getattr(d, 'downloads', None)) for d in r][:25])
    except Exception as e: print(q, 'ERR', e)
try:
    print('## common-pile datasets:', sorted(d.id for d in api.list_datasets(author='common-pile', limit=300) if 'filtered' in d.id))
except Exception as e: print('cp ERR', e)
fs = [f for f in api.list_repo_files('HuggingFaceFW/fineweb-edu', repo_type='dataset') if f.startswith('data/') and f.endswith('.parquet')]
print('## fineweb-edu parquet files:', len(fs))
