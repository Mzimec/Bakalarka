"""FFI for the C++ forward pass on the existing numeric feature schemas."""

import ctypes as c
from functools import lru_cache

import numpy as np


_Double = c.POINTER(c.c_double)
_Index = c.POINTER(c.c_int64)


class _Rows(c.Structure):
    _fields_ = [('count', c.c_size_t), ('width', c.c_size_t), ('values', _Double),
                ('owner', _Index), ('source', _Index), ('target', _Index), ('bundle', _Index), ('parent', _Index)]

    def __init__(self, values, *, owner=None, source=None, target=None, bundle=None, parent=None):
        values = np.ascontiguousarray(values, dtype=np.float64)
        columns = [None if column is None else np.ascontiguousarray(column, dtype=np.int64)
                   for column in (owner, source, target, bundle, parent)]
        if any(column is not None and column.shape != (len(values),) for column in columns):
            raise ValueError('Invalid native model index column')
        super().__init__(*values.shape, values.ctypes.data_as(_Double),
                         *(None if column is None else column.ctypes.data_as(_Index) for column in columns))
        self.arrays = (values, columns)


class _Layer(c.Structure):
    _fields_ = [('weights', _Double), ('bias', _Double)]


class _Weights(c.Structure):
    _fields_ = [('hidden', c.c_size_t)] + [
        (layer, _Layer) for layer in ('state', 'action', 'semantic', 'entity', 'relation', 'argument')
    ] + [('policy_head', _Double), ('value_head', _Double), ('value_bias', c.c_double), ('argument_tree', _Double)]


class _Batch(c.Structure):
    _fields_ = [(key, _Rows) for key in ('states', 'actions', 'semantics', 'entities', 'relations', 'arguments')
                ] + [('groups', c.c_size_t), ('bundles', c.c_size_t)]


@lru_cache(maxsize=4)
def load_forward(library):
    function = c.CDLL(library).cards_policy_value_predict
    function.argtypes = [c.POINTER(_Weights), c.POINTER(_Batch), _Double, _Double]
    function.restype = c.c_bool
    return function


def predict(model, states, actions, *, groups=0, bundles=0, semantics=None, entities=None,
            relations=None, arguments=None):
    """Evaluate packed rows in C++ with the active checkpoint weights."""
    hidden = model.hidden
    matrices = []

    def weight(name, shape):
        matrix = np.ascontiguousarray(model.weights[name], dtype=np.float64)
        if matrix.shape != shape:
            raise ValueError(f'Invalid native model parameter shape for {name}')
        matrices.append(matrix)
        return matrix.ctypes.data_as(_Double)

    def layer(name, width):
        return _Layer(weight('w'+name, (width, hidden)), weight('b'+name, (hidden,)))

    widths = (states.width, actions.width)
    tree = None
    layers = [_Layer() for _ in range(4)]
    if groups:
        widths = (states.width + groups*(hidden+1) + hidden+1, actions.width + 3*hidden)
        layers = [layer('sem', semantics.width), layer('entity', entities.width + hidden),
                  layer('relation', relations.width + 2*hidden), layer('argument', arguments.width + 3*hidden)]
        if 'wtree' in model.weights:
            tree = weight('wtree', (hidden, hidden))
    weights = _Weights(hidden, layer('s', widths[0]), layer('a', widths[1]), *layers,
                       weight('wp', (hidden,)), weight('wv', (hidden,)), float(model.weights['bv'][0]), tree)
    empty = _Rows(np.empty((0, 0)))
    batch = _Batch(states, actions, semantics or empty, entities or empty, relations or empty,
                   arguments or empty, groups, bundles)
    logits, values = np.empty(actions.count), np.empty(states.count)
    if not load_forward(model._native_library)(c.byref(weights), c.byref(batch),
                                                logits.ctypes.data_as(_Double), values.ctypes.data_as(_Double)):
        raise RuntimeError('C++ policy/value inference rejected the batch')
    return logits, values
