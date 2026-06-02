import sys,os
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gyan_kshetra import KnowledgeField
from gyan_kshetra.teacher.super_teacher import SuperTeacher
from gyan_kshetra.composer.fluid_composer import FluidComposer
from gyan_kshetra.core.simulation import FieldSimulation
from gyan_kshetra.utils.embedding import text_to_vector

field=KnowledgeField(dim=128,max_vectors=10000)
teacher=SuperTeacher(field)
composer=FluidComposer()
sim=FieldSimulation(field)

data=['भारत की राजधानी नई दिल्ली है।','Python is a programming language.','Water is H2O.','Gravity causes objects to fall.']
for text in data:
    n=teacher.teach(text)
    print(f'Taught: {n} vectors')

print(f'\n📊 Model: {field.concept_count_str} ({field.total_vectors} vectors)')

for q in ['What is Python?','भारत की राजधानी क्या है?','What causes gravity?']:
    qv=text_to_vector(q,dim=128)
    active=field.activate(qv,threshold=0.3,top_k=3)
    active=field.spread_activation(active,steps=2)
    answer=composer.compose(q,active)
    print(f'  Q: {q}\n  A: {answer}\n')

print('🔮 Simulation: What if water freezes?')
extrapolated=sim.extrapolate('water freezes',field,steps=3)
for v in extrapolated[:5]:print(f'    - {v.label[:60]} (act={v.activation:.2f})')
print(f'\n✅ Model: {field.concept_count_str}')