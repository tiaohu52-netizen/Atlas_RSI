"""Persist, reload, and experiment on a rational linear state representation without its source model."""
import json
from pathlib import Path

from ..linear_equivalence import LinearRepresentation, number, wire
from .active import Surface
from .files import save_bytes
from .readouts import saved_projection

FORMAT = "atlas-rational-linear-representation-v1"


def read_definition(value):
    if isinstance(value,dict) and "path" in value:
        value = json.loads(Path(value["path"]).read_bytes())
        if value.get("format") != FORMAT:
            raise ValueError("expected a saved exact linear representation")
        return value["representation"]
    return value


def save_definition(directory, definition, source):
    record = dict(format=FORMAT,representation=definition,source=source)
    data = json.dumps(record,sort_keys=True,allow_nan=False,ensure_ascii=False,separators=(",",":")).encode()
    return save_bytes(directory,data,".json")


class ExactModel(LinearRepresentation):
    def forward(self, start, word):
        """A named seed, or a linear combination of named seeds, followed by ordered actions."""
        if isinstance(start,dict):
            state = {}
            for name,weight in start.items():
                scale = number(weight)
                for i,value in self.initial[name].items():
                    state[i] = state.get(i,0)+scale*value
            for action in word:
                state = self.step(state,action)
        else:
            state = self.at(start,word)
        return {name:wire(value) for name,value in self.output(state).items()}

    def atlas_experiment_surface(self, options):
        from .active import InputsUnavailable
        start = options.get("initial_state",next(iter(self.initial)))
        schedule = options.get("action_sequence",list(self.actions))
        if not isinstance(schedule,list) or any(action not in self.actions for action in schedule):
            raise ValueError("action_sequence must name actions of the saved mathematical model")
        if not schedule:
            raise InputsUnavailable("the supplied study has no action slots to vary")
        axes = tuple(f"{i}/{action}" for i,action in enumerate(schedule))
        calls = 0
        names = list(self.readout)
        desc = dict(leaves=[dict(path=[k],indices=[0],offset=i,shape=[],scope="exact scalar projected to binary64")
                            for i,k in enumerate(names)])
        desc,columns = saved_projection(desc,options,len(names))
        def observe(active):
            nonlocal calls
            calls += 1
            word = [action for key,action in zip(axes,schedule) if key in active]
            output = self.forward(start,word)
            idx = columns if columns is not None else range(len(names))
            return tuple(float(number(output[names[i]])) for i in idx)
        return Surface(axes,observe,dict(source="exact rational state transitions", initial_state=start,
                                        action_sequence=schedule),desc,lambda:calls)
