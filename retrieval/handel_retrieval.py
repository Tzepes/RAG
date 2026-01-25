def format_references(chunks):
    refs = set()
    for c in chunks:
        refs.add(f"{c['paper_id']} (page {c['page']})")
    return sorted(refs)