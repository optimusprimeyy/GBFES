"""Accepted original-GB edges must induce complete connected components."""
import itertools
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'GBFES'))
from benchmark_shallow import load_file
core=load_file('gbfes_merge_regression',ROOT/'GBFES/GBFES.py')


def partition(mapping,identities=None):
    identities=list(range(len(mapping))) if identities is None else identities
    return {frozenset(identities[i] for i in mapping if mapping[i]==key)
            for key in set(mapping.values())}


def reference_graph(distance,balls):
    # Independent graph traversal, using exactly the original acceptance rule.
    n=len(balls)
    counts=[sum(distance[i,j]<0 for j in range(n) if i!=j) for i in range(n)]
    neighbors=[set() for _ in range(n)]
    for i in range(n):
        for j in range(i+1,n):
            threshold=min(balls[i].radius,balls[j].radius)/(min(counts[i],counts[j])+1)
            if distance[i,j]<threshold:
                neighbors[i].add(j);neighbors[j].add(i)
    remaining=set(range(n));groups=set()
    while remaining:
        todo=[min(remaining)];component=set()
        while todo:
            item=todo.pop()
            if item in component:continue
            component.add(item);todo.extend(neighbors[item]-component)
        remaining-=component;groups.add(frozenset(component))
    return groups,neighbors


class MergeTests(unittest.TestCase):
    def test_bridge_into_an_existing_group(self):
        balls=[SimpleNamespace(center=np.array([v]),radius=1.) for v in [0.,4.4,2.2]]
        distance=core.get_Dist_GB(balls,3)
        self.assertEqual(partition(core.merge_GBs(distance,balls)),{frozenset([0,1,2])})

    def test_geometry_partition_invariant_under_all_permutations(self):
        positions=[0.,4.4,2.2,15.]
        expected={frozenset([0,1,2]),frozenset([3])}
        for order in itertools.permutations(range(4)):
            balls=[SimpleNamespace(center=np.array([positions[i]]),radius=1.) for i in order]
            result=core.merge_GBs(core.get_Dist_GB(balls,4),balls)
            self.assertEqual(partition(result,order),expected)

    def test_bridge_between_two_populated_components(self):
        distance=np.full((4,4),10.);np.fill_diagonal(distance,-2.)
        for i,j in [(0,1),(0,3),(2,3)]:distance[i,j]=distance[j,i]=.2
        balls=[SimpleNamespace(radius=1.) for _ in range(4)]
        self.assertEqual(partition(core.merge_GBs(distance,balls)),{frozenset(range(4))})

    def test_empty_singleton_and_disconnected(self):
        self.assertEqual(core.merge_GBs(np.empty((0,0)),[]),{})
        self.assertEqual(core.merge_GBs(np.array([[-2.]]),[SimpleNamespace(radius=1.)]),{0:0})
        balls=[SimpleNamespace(radius=1.) for _ in range(3)]
        matrix=np.full((3,3),5.);np.fill_diagonal(matrix,-2.)
        self.assertEqual(core.merge_GBs(matrix,balls),{0:0,1:1,2:2})

    def test_random_graph_oracle_and_input_immutability(self):
        rng=np.random.default_rng(65)
        for n in range(2,15):
            for _ in range(8):
                matrix=rng.uniform(-.5,3,(n,n));matrix=(matrix+matrix.T)/2
                balls=[SimpleNamespace(radius=float(rng.uniform(.2,2))) for _ in range(n)]
                before=matrix.copy();radii=[b.radius for b in balls]
                expected,neighbors=reference_graph(matrix,balls)
                actual=core.merge_GBs(matrix,balls)
                self.assertEqual(set(actual),set(range(n)))
                self.assertEqual(partition(actual),expected)
                for i in range(n):
                    for j in neighbors[i]:self.assertEqual(actual[i],actual[j])
                np.testing.assert_array_equal(matrix,before)
                self.assertEqual(radii,[b.radius for b in balls])


if __name__=='__main__':unittest.main()
