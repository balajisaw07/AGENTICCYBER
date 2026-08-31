"""Fix all non-ASCII characters in Python source files for Windows console compatibility."""
import pathlib

replacements = {
    '\u2014': '--',
    '\u2013': '-',
    '\u2192': '->',
    '\u2190': '<-',
    '\u2713': 'OK',
    '\u274c': 'X',
    '\u2705': 'OK',
    '\u2b1c': '[ ]',
    '\u2550': '=',
    '\u2500': '-',
    '\u2212': '-',
}

files = list(pathlib.Path(r'D:\Balaji\Mastercard').rglob('*.py'))
fixed_count = 0
for f in files:
    if '__pycache__' in str(f):
        continue
    if f.name == 'fix_encoding.py':
        continue
    try:
        text = f.read_text(encoding='utf-8')
        new_text = text
        for ch, repl in replacements.items():
            new_text = new_text.replace(ch, repl)
        if new_text != text:
            f.write_text(new_text, encoding='utf-8')
            print(f'Fixed: {f.name}')
            fixed_count += 1
    except Exception as e:
        print(f'Error {f.name}: {e}')

print(f'Done. Fixed {fixed_count} files.')
