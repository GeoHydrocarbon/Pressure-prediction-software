"""Per-input header mappings; old projects retain their shared mapping."""
def input_headers(config,kind):
    return config.get('input_headers',{}).get(kind,config['header_fields'])
