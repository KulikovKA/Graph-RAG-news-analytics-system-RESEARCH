"""Research-only extended path-depth replay of the pinned comparison graph."""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import inspect
from time import perf_counter

LIMITS = (5, 10, 20, 50, 75, 100, 125, 150)


@lru_cache(maxsize=1)
def _extended_ranker():
    # Меняем только проверку верхней границы в изолированной копии функции.
    from cgraph import path_reranking
    source = inspect.getsource(path_reranking.rerank_paths)
    before = 'if type(top_k) is not int or not 1 <= top_k <= 5:'
    after = 'if type(top_k) is not int or not 1 <= top_k <= 150:'
    if source.count(before) != 1:
        raise RuntimeError('Pinned path ranker guard has changed')
    scope = dict(path_reranking.__dict__)
    exec(compile(source.replace(before, after), path_reranking.__file__, 'exec'), scope)
    return scope['rerank_paths']


def _windows(paths, cap):
    from cgraph.comparison.adapters import digest
    results, seen = [], set()
    for row in paths:
        bundle = row['evidence']
        if not bundle['navigation_valid'] or bundle['status'] != 'valid':
            continue
        for edge in bundle['edges']:
            for source in edge['source_relations']:
                for window in source['windows']:
                    if window['status'] != 'valid':
                        continue
                    identity = [window[k] for k in ('document_id', 'text_sha256', 'start', 'end')]
                    key = digest(identity)
                    if key not in seen:
                        seen.add(key)
                        results.append(dict(id=key, **{k: window[k] for k in
                            ('document_id', 'text_sha256', 'start', 'end', 'text')}, score=1/(len(results)+1)))
    return results[:cap]


class PreparedGraph:
    def __init__(self, ranking, pinned, raw, evidence, linked, analysis, cap, timing, max_limit=150):
        self.ranking, self.pinned, self.raw, self.evidence = ranking, pinned, raw, evidence
        self.cap, self.timing, self.linked = cap, timing, linked
        self.max_limit = max_limit
        diagnostics = raw['diagnostics']
        self.diagnostics = dict(candidates_examined=len(raw['paths']),
            nodes_read=diagnostics['nodes_examined'], edges_read=diagnostics['relationships_examined'],
            limits_hit=deepcopy(diagnostics['limits_hit']))
        reasons = Counter(item['reason'] for item in ranking['excluded'] if item['reason'] != 'outside_top_k')
        self.stages = dict(
            ner=dict(mentions=len(analysis['mentions']), mention_ids=[m['mention_id'] for m in analysis['mentions']],
                     warnings=analysis.get('warnings', [])),
            entity_linking=dict(candidates=len(linked['candidates']), unresolved_mentions=linked['unresolved_mentions'],
                                abstained=linked['abstained']),
            seeds=dict(count=min(len(linked['seeds']), 32), ids=[s['node_key'] for s in linked['seeds'][:32]],
                       truncated=len(linked['seeds']) > 32),
            bfs=dict(paths=len(raw['paths']), truncated=raw['truncated'], diagnostics=deepcopy(diagnostics)),
            evidence=dict(bundles=len(evidence), statuses=dict(Counter(e['status'] for e in evidence)),
                          reasons=dict(Counter(reason for e in evidence for reason in e.get('reasons', [])))),
            rerank=dict(input_paths=ranking['ranking_diagnostics']['input_paths'],
                        eligible_paths=ranking['ranking_diagnostics']['eligible_paths'],
                        reasons=dict(reasons), reason=ranking['reason']),
            parity_5=True)

    def candidates(self, limit):
        if type(limit) is not int or limit not in LIMITS or limit > self.max_limit:
            raise ValueError('Unsupported research path limit')
        return _windows(self.ranking['paths'][:limit], self.cap)

    def returned_paths(self, limit):
        if type(limit) is not int or limit not in LIMITS or limit > self.max_limit:
            raise ValueError('Unsupported research path limit')
        return len(self.ranking['paths'][:limit])

    def stages_for(self, limit):
        rows = self.candidates(limit)
        selected = self.ranking['paths'][:limit]
        docs = [r['document_id'] for r in rows]
        seed_docs = list(dict.fromkeys(s['document_id'] for s in self.linked['seeds'][:32]))
        linked_docs = list(dict.fromkeys(s['document_id'] for s in self.linked['candidates']))
        bfs_docs = sorted({d for p in self.raw['paths'] for d in p['document_ids']})
        valid_docs = sorted({w['document_id'] for b in self.evidence if b['status'] == 'valid'
            and b['navigation_valid'] for e in b['edges'] for s in e['source_relations']
            for w in s['windows'] if w['status'] == 'valid'})
        selected_docs = sorted({w['document_id'] for p in selected for e in p['evidence']['edges']
            for s in e['source_relations'] for w in s['windows'] if w['status'] == 'valid'})
        return [
            dict(stage='ner', candidates=self.stages['ner']['mentions'], document_ids=None,
                 warnings=self.stages['ner']['warnings']),
            dict(stage='entity_linking', candidates=len(self.linked['candidates']), document_ids=linked_docs,
                 excluded=self.linked['unresolved_mentions']),
            dict(stage='seeds', candidates=self.stages['seeds']['count'], document_ids=seed_docs,
                 limits={'max_seeds': 32, 'truncated': self.stages['seeds']['truncated']}),
            dict(stage='bfs', candidates=len(self.raw['paths']), document_ids=bfs_docs,
                 limits=self.diagnostics['limits_hit']),
            dict(stage='evidence', candidates=self.stages['rerank']['eligible_paths'], document_ids=valid_docs,
                 excluded=self.stages['rerank']['reasons'], evidence_statuses=self.stages['evidence']['statuses'],
                 evidence_reasons=self.stages['evidence']['reasons']),
            dict(stage='path_rerank', candidates=len(selected), document_ids=selected_docs,
                 limits={'path_limit': limit, 'reached': len(selected) == limit},
                 excluded={'outside_top_k': sum(item['reason'] == 'outside_top_k'
                                                for item in self.ranking['excluded'])
                           + len(self.ranking['paths']) - len(selected)}),
            dict(stage='windows', candidates=len(rows), document_ids=list(dict.fromkeys(docs)),
                 limits={'candidate_cap': self.cap}),
            dict(stage='document_dedup', candidates=len(set(docs)), document_ids=list(dict.fromkeys(docs)),
                 excluded={'duplicate_windows': len(docs) - len(set(docs))}),
        ]


def prepare_graph(graph, query, profile, analysis, max_limit=150):
    from cgraph.entity_linking_v2 import LinkingPolicy
    from cgraph.graph_retrieval import TraversalLimits
    from cgraph.evidence_extraction import extract_evidence
    from cgraph.path_reranking import rerank_paths
    if analysis['text'] != query.text or graph.linker is None:
        raise ValueError('Missing query-only analysis or linker')
    if type(max_limit) is not int or max_limit not in LIMITS:
        raise ValueError('Unsupported research path limit')
    timing = {}
    start = perf_counter()
    policy = LinkingPolicy(profile['cosine'], 0.5, profile['initial_entities'], profile['relevance_threshold'])
    linked = graph.linker.link(analysis, policy)
    seeds = linked['seeds'][:32]
    timing['entity_linking'] = perf_counter() - start
    limits = TraversalLimits(max_hops=profile['bfs_depth'], max_neighbors=profile['neighbors'],
        max_relationships=profile['edges'], max_candidates=profile['candidates'], max_seeds=32)
    start = perf_counter()
    raw = graph.retriever._retrieve(graph.transaction, seeds, limits, seed_fair=False, mode='A', measure=True)
    timing['bfs'] = perf_counter() - start
    start = perf_counter()
    evidence = extract_evidence(raw['paths'], graph.documents, namespace=graph.seal['namespace'],
                                graph_fingerprint=raw['graph_fingerprint'])
    timing['evidence'] = perf_counter() - start
    start = perf_counter()
    ranker = rerank_paths if max_limit == 5 else _extended_ranker()
    ranking = ranker(query.text, raw, evidence, seeds, policy='C', top_k=max_limit)
    timing['rerank'] = perf_counter() - start
    start = perf_counter()
    pinned = ranking if max_limit == 5 else rerank_paths(query.text, raw, evidence, seeds, policy='C', top_k=5)
    timing['parity_check'] = perf_counter() - start
    if ranking['paths'][:5] != pinned['paths']:
        raise RuntimeError('Extended C ranker does not match pinned C at limit 5')
    timing['retrieval_seconds'] = timing['entity_linking'] + timing['bfs'] + timing['evidence']
    timing['reranking_seconds'] = timing['rerank']
    return PreparedGraph(ranking, pinned, raw, evidence, linked, analysis, profile['candidates'], timing, max_limit)
