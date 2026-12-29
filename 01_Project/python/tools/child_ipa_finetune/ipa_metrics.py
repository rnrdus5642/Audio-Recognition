import copy
from rapidfuzz.distance import Levenshtein


def empty_score():
    return {'records':0,'errors':0,'reference':0,'exact':0,'nonblank':0,'seconds':0.}


def add_score(total,reference,hypothesis,seconds):
    # Lists are intentional: tɕʰ and k̚ are one phone each, not 3/2 characters.
    if not isinstance(reference,list) or not isinstance(hypothesis,list):
        raise TypeError('PER requires atomic phone lists')
    total['records']+=1; total['seconds']+=seconds
    total['errors']+=Levenshtein.distance(reference,hypothesis)
    total['reference']+=len(reference)
    total['exact']+=reference==hypothesis; total['nonblank']+=bool(hypothesis)


def finish_score(state):
    result=copy.deepcopy(state)
    for registry in ('groups','speakers'):
        for value in result[registry].values():
            value['per']=value['errors']/max(1,value['reference'])
            value['exact_fraction']=value['exact']/max(1,value['records'])
    ages=[result['groups'][f'age:{age}']['per'] for age in (3,4,5,6) if f'age:{age}' in result['groups']]
    result['macro_per']=sum(ages)/len(ages)
    all_=result['groups']['all']
    result['nonblank_fraction']=all_['nonblank']/all_['records']
    result['metric']='atomic_IPA_phone_error_rate'
    return result
