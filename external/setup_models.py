"""Fetch pinned upstream components for local use; never run during evaluation."""
import ast
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

SOURCES = {
    'CalW': ('yangyq505/MHRWR/193f3f53502eebd0b63bf0565a834419511db61a/Code/CalW.py', None),
    'mfgnn_model': ('Chliming/MFGNN/52473a0d723041532fa804b222395a92da2547eb/model.py', {'GIN'}),
    'gclmtp_model': ('sheng-n/GCLMTP/c8cedc2b50cc95dbb91aa6d2c06cbdfebaaf6a98/code/model.py',
                     {'lalacians_norm', 'GCNConv', 'Encoder', 'Discriminator', 'GCLMTP'}),
    'csglmd_layer': ('sheng-n/CSGLMD/4ca68cd2dd33fba2542824c11215b4bf60e799c0/code/layer.py',
                     {'reset_parameters', 'Discriminator', 'AvgReadout', 'MLP', 'CSGLMD'}),
}


def adapt(text, names):
    tree = ast.parse(text)
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
               and getattr(n, 'module', None) != 'parms_setting' and n.names[0].name != 'xlrd']
    defs = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
            and (names is None or n.name in names)]
    if names and {n.name for n in defs} != names:
        raise ValueError('Unexpected upstream API')
    for node in defs:
        if node.name == 'W':
            node.body = [n for n in node.body if not (isinstance(n, ast.Expr)
                         and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == 'np.savetxt')]
        if node.name == 'CSGLMD':
            # The task adapter supplies global indices, not disease-specific offsets.
            forward = next(n for n in node.body if getattr(n, 'name', '') == 'forward')
            branches = [i for i, n in enumerate(forward.body) if isinstance(n, ast.If)
                        and 'args.task_type' in ast.unparse(n.test)]
            if len(branches) != 3 or branches[-1] - branches[0] != 2:
                raise ValueError('Unexpected task selector')
            forward.body[branches[0]:branches[-1]+1] = ast.parse(
                'entity1 = x2_o[idx[0]]; entity2 = x2_o[idx[1]]').body
    tree.body = imports + defs
    return ast.unparse(tree) + '\n'


def main():
    target = Path(__file__).resolve().parent / 'adapted'
    if target.exists():
        raise SystemExit('Local adapted/ already exists; refusing to overwrite it.')
    with TemporaryDirectory(dir=target.parent) as temp:
        staging = Path(temp) / 'adapted'
        staging.mkdir()
        for name, (source, names) in SOURCES.items():
            print('Preparing', name)
            with urlopen('https://raw.githubusercontent.com/' + source, timeout=45) as response:
                code = adapt(response.read().decode('utf-8-sig'), names)
            compile(code, name, 'exec')
            (staging / (name + '.py')).write_text('# Locally adapted from ' + source + '\n' + code, encoding='utf8')
        staging.rename(target)


if __name__ == '__main__':
    main()
