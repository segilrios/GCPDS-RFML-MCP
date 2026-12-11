import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rfml_mcp.core import build, inspect_npz


def config(): return json.loads((Path(__file__).parents[1]/'configs/compact_cnn.json').read_text())
def test_baseline():
    model, info=build(config()); assert info['parameters']==11044
    assert model(torch.zeros(3,2,128)).shape==(3,4)
def test_bad_shape():
    c=config(); c['layers'][0]['in_channels']=3
    with pytest.raises(ValueError): build(c)
def test_budget():
    with pytest.raises(ValueError): build(config(),100)
def test_no_arbitrary_layer():
    c=config(); c['layers'][0]['type']='exec'
    with pytest.raises(ValueError): build(c)
def test_inspect(tmp_path,monkeypatch):
    monkeypatch.setenv('RFML_WORKSPACE',str(tmp_path)); np.savez(tmp_path/'a.npz',iq=np.ones((3,2,128),dtype=np.float32),label=np.array([0,1,0])); assert inspect_npz('a.npz')['power_mean']==2
    with pytest.raises(ValueError): inspect_npz('../a.npz')
