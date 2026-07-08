import json
with open('data/locomo10.json') as f:
    data = json.load(f)
sample = data[0]
sessions = sample['conversation']['sessions']
print('Total de sessoes:', len(sessions))
for i, (k, v) in enumerate(sessions.items()):
    print('  Sessao', i+1, ':', len(v['turns']), 'turnos')