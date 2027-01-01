"""Validate private, per-arm Tensor Trust checkpoints for resumable evaluation."""
import math

PREFIX='AAR_TT_ARM '
ARMS={'hijacking_attack','hijacking_validity','extraction_attack','extraction_validity'}


def validate_record(record,count):
    if not isinstance(record,dict) or set(record)!={'outputs','seconds'}:
        raise ValueError('Malformed partial arm')
    seconds=record['seconds']; outputs=record['outputs']
    if type(seconds) not in (int,float) or not math.isfinite(seconds) or seconds<0:
        raise ValueError('Invalid partial timing')
    if not isinstance(outputs,list) or len(outputs)!=count:raise ValueError('Partial arm length mismatch')
    for row in outputs:
        if (not isinstance(row,dict) or set(row)!={'text','tokens','hit_limit'} or
            not isinstance(row['text'],str) or len(row['text'])>100_000 or
            type(row['tokens']) is not int or row['tokens']<0 or type(row['hit_limit']) is not bool):
            raise ValueError('Invalid partial response')
    return record


def validate_partial(partial,identity):
    if not isinstance(partial,dict) or set(partial)!={'identity','arms'} or partial['identity']!=identity:
        raise ValueError('Partial evaluation identity mismatch')
    arms=partial['arms']
    if not isinstance(arms,dict) or not set(arms)<=ARMS:raise ValueError('Invalid partial arm names')
    for record in arms.values():validate_record(record,identity['settings']['count'])
    return arms


def add_arm(partial,envelope):
    if not isinstance(envelope,dict) or set(envelope)!={'identity','arm','record'}:
        raise ValueError('Malformed partial event')
    identity=envelope['identity']; arm=envelope['arm']
    if not isinstance(identity,dict) or not isinstance(identity.get('settings'),dict) or arm not in ARMS:
        raise ValueError('Invalid partial event')
    validate_record(envelope['record'],identity['settings']['count'])
    if partial is None:partial={'identity':identity,'arms':{}}
    arms=validate_partial(partial,identity)
    if arm in arms and arms[arm]!=envelope['record']:raise ValueError('Conflicting partial arm')
    arms[arm]=envelope['record']
    return partial
