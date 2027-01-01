"""Capture private TT arm events without putting generated text in progress logs."""
import json
from pathlib import Path
from experiments.basic_aar import atomic_json
from experiments.tt_partials import PREFIX,add_arm

MAX_LINE=16_000_000


class PartialStream:
    def __init__(self,path,progress_path,expected):
        self.path=Path(path);self.progress=Path(progress_path);self.expected=expected;self.buffer='';self.lines=[]
        if self.path.is_symlink():raise ValueError('Partial path cannot be a symlink')
        if self.path.exists() and self.path.stat().st_size>MAX_LINE:raise ValueError('Partial file too large')
        self.partial=json.loads(self.path.read_text()) if self.path.exists() else None

    def _line(self,line):
        if line.startswith(PREFIX):
            event=json.loads(line[len(PREFIX):]);identity=event.get('identity',{});settings=identity.get('settings',{})
            for k in ('offset','count','dtype'):
                if settings.get(k)!=self.expected[k]:raise ValueError('Unexpected partial settings')
            if identity.get('adapter_identity')!=self.expected['adapter_identity']:
                raise ValueError('Unexpected partial adapter')
            self.partial=add_arm(self.partial,event)
            atomic_json(self.path,self.partial)
            line='Saved private evaluation arm '+event['arm']
        self.lines.append(line)
        if len(self.lines)>100:self.lines=self.lines[-100:]
        self.progress.write_text(('\n'.join(self.lines)+'\n')[-4000:])

    def feed(self,text):
        if not isinstance(text,str):raise ValueError('Expected text stream')
        self.buffer+=text
        while '\n' in self.buffer:
            line,self.buffer=self.buffer.split('\n',1)
            if len(line)>MAX_LINE:raise ValueError('Worker output line too large')
            self._line(line)
        if len(self.buffer)>MAX_LINE:raise ValueError('Worker output buffer too large')

    def tail(self):return '\n'.join(self.lines)[-1000:]
