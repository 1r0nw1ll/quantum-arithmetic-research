#!/usr/bin/env python3
"""Exact mod-24 QA observer, phase charts, certificate, and replay.

QA coordinates use No-Zero residues 1..24. Phase labels and table indices
are software labels, not QA coordinates. Standard library only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
import json
from math import gcd
from pathlib import Path
import sys

QA_COMPLIANCE = "library_module — exact discrete mod-24 observer"
MODULUS = 24
REPO_COMMIT = "ae6792d8e7c9e724c12736ee001e18906abce1c5"
UNIT_BASIS = (5, 7, 23)
UNITS = (1, 5, 7, 11, 23, 19, 17, 13)  # Three-bit XOR order.
GENERATORS = ("T", "T2", "C")
CONTRACTS = {
    "T": {"id": "QA_T_NOZERO.v1", "matrix": [[0,1],[1,1]], "canonical_steps": 1},
    "T2": {"id": "QA_T2_NOZERO.v1", "matrix": [[1,1],[1,2]], "canonical_steps": 2},
    "C": {"id": "QA_COMPLEMENT_NOZERO.v1", "matrix": [[23,0],[0,23]], "canonical_steps": None}}
SCOPE = {"domain": "all 576 mod-24 pair states", "verification": "exact finite replay",
         "measurement_benchmark": False, "Lean_formalization": False,
         "meta_validator_registered": False, "remote_repository_modified": False}


class CertificateError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def require(condition, code, message):
    if not condition:
        raise CertificateError(code, message)


def qa_mod(n):
    return (n-1) % MODULUS + 1


def all_states():
    return [(b,e) for b in range(1,25) for e in range(1,25)]


def check_pair(pair):
    require(len(pair) == 2 and all(type(x) is int and 1 <= x <= 24 for x in pair),
            "BAD_STATE", "QA coordinates must be integers in 1..24")
    return tuple(pair)


def qa_step(pair, generator="T"):
    b,e = check_pair(pair)
    if generator == "T": return e, qa_mod(b+e)
    if generator == "T2": return qa_mod(b+e), qa_mod(b+2*e)
    if generator == "C": return qa_mod(-b), qa_mod(-e)
    raise CertificateError("BAD_GENERATOR", "Specify T, T2, or C")


def scalar(pair, unit):
    return tuple(qa_mod(unit*x) for x in pair)


def observation(pair):
    b,e = check_pair(pair)
    d,a = b+e,b+2*e
    C = 2*d*e
    F = a*b
    G = d*d+e*e
    E = e*e
    return tuple(qa_mod(x) for x in (C,F,G,E))


def observation_step(obs, generator="T"):
    if generator == "C": return tuple(obs)
    if generator == "T2": return observation_step(observation_step(obs, "T"), "T")
    require(generator == "T", "BAD_GENERATOR", "Specify T, T2, or C")
    C,F,G,E = obs
    return tuple(qa_mod(x) for x in (C+F+G, C+E, C+2*G-E, G-E))


def affine_label(label, parameters):
    branch, unit = label >> 3, label & 7
    unit_out = unit ^ parameters["unit_xor"] ^ (parameters["branch_shear"] if branch else 0)
    branch_out = branch ^ parameters["branch_xor"]
    return unit_out | (branch_out << 3)


@dataclass(frozen=True)
class LiftedState24:
    observation: tuple[int,int,int,int]
    phase: int


class PhaseObserver24:
    """Integer observable update plus finite phase permutations.

    encode requires an initial QA pair. After initialization, advance uses
    only the observation and phase; it never recovers the hidden pair.
    """
    def __init__(self):
        fibres = defaultdict(list)
        for s in all_states(): fibres[observation(s)].append(s)
        self.rows = {}
        self.encoder = {}
        for obs, fibre in sorted(fibres.items()):
            primitive = all(gcd(*s,24) == 1 for s in fibre)
            representatives = []
            if primitive:
                unseen = set(fibre)
                while unseen:
                    rep = min(unseen)
                    representatives.append(rep)
                    unseen -= {scalar(rep,r) for r in UNITS}
                require(len(representatives) == 2, "BAD_UNIT_CHART", "Need two free unit orbits")
                ordered = [scalar(rep,r) for rep in representatives for r in UNITS]
            else:
                ordered = sorted(fibre)
            row = {"observation": list(obs), "primitive": primitive,
                   "chart": "three_unit_bits_plus_branch" if primitive else "ordered_fibre",
                   "phase_size": len(ordered), "phase_bits": (len(ordered)-1).bit_length(),
                   "representatives": [list(x) for x in representatives],
                   "states_by_phase": [list(x) for x in ordered], "updates": {}, "unit_permutations": []}
            self.rows[obs] = row
            for label,s in enumerate(ordered): self.encoder[s] = LiftedState24(obs,label)
        for obs,row in self.rows.items():
            fibre = [tuple(s) for s in row["states_by_phase"]]
            for generator in GENERATORS:
                encoded = [self.encoder[qa_step(s,generator)] for s in fibre]
                target_obs = {s.observation for s in encoded}
                require(len(target_obs) == 1, "OBSERVATION_NOT_CLOSED", "Refined observation is not autonomous")
                permutation = [s.phase for s in encoded]
                update = {"next_observation": list(encoded[0].observation), "permutation": permutation}
                if row["primitive"]:
                    first,second = encoded[0].phase, encoded[8].phase
                    update["affine"] = {"branch_xor": first >> 3, "unit_xor": first & 7,
                                        "branch_shear": (first ^ second) & 7}
                    require(all(affine_label(i,update["affine"]) == permutation[i] for i in range(16)),
                            "AFFINE_IDENTITY", "Primitive phase update is not the stated affine map")
                row["updates"][generator] = update
            for unit in UNITS:
                labels = [self.encoder[scalar(s,unit)].phase for s in fibre]
                require(all(self.encoder[scalar(s,unit)].observation == obs for s in fibre),
                        "UNIT_OBSERVATION", "A unit changed a quadratic observation")
                row["unit_permutations"].append(labels)

    def encode(self, pair):
        return self.encoder[check_pair(pair)]

    def encode_zero(self, pair):
        require(len(pair)==2 and all(type(x) is int and 0 <= x < 24 for x in pair),
                "BAD_STATE", "Zero-encoded coordinates must be integers in 0..23")
        return self.encode(tuple(qa_mod(x) for x in pair))

    def _check_lift(self, lifted):
        require(lifted.observation in self.rows, "BAD_OBSERVATION", "Unknown observation")
        row = self.rows[lifted.observation]
        require(type(lifted.phase) is int and 0 <= lifted.phase < row["phase_size"],
                "BAD_PHASE", "Invalid phase label for this fibre")
        return row

    def decode(self, lifted):
        row = self._check_lift(lifted)
        return tuple(row["states_by_phase"][lifted.phase])

    def decode_zero(self, lifted):
        return tuple(x%24 for x in self.decode(lifted))

    def advance(self, lifted, steps=1, *, generator="T"):
        require(generator in GENERATORS, "BAD_GENERATOR", "Specify T, T2, or C")
        require(type(steps) is int and steps >= 0, "BAD_STEPS", "Steps must be a nonnegative integer")
        self._check_lift(lifted)  # Validate labels without decoding the pair.
        obs,label = lifted.observation,lifted.phase
        for _ in range(steps):
            row = self.rows[obs]
            update = row["updates"][generator]
            label = affine_label(label,update["affine"]) if row["primitive"] else update["permutation"][label]
            obs = observation_step(obs,generator)
        return LiftedState24(obs,label)

    def scale(self, lifted, unit):
        require(type(unit) is int and unit in UNITS, "BAD_UNIT", "Unit must be coprime to 24")
        self._check_lift(lifted)
        j = UNITS.index(unit)
        row = self.rows[lifted.observation]
        label = lifted.phase ^ j if row["primitive"] else row["unit_permutations"][j][lifted.phase]
        return LiftedState24(lifted.observation,label)

    def phase_transport(self, obs, steps, generator="T"):
        require(obs in self.rows, "BAD_OBSERVATION", "Unknown observation")
        require(type(steps) is int and steps >= 0, "BAD_STEPS", "Steps must be a nonnegative integer")
        require(generator in GENERATORS, "BAD_GENERATOR", "Specify T, T2, or C")
        labels = list(range(self.rows[obs]["phase_size"]))
        for _ in range(steps):
            update = self.rows[obs]["updates"][generator]
            labels = [update["permutation"][j] for j in labels]
            obs = tuple(update["next_observation"])
        return obs,labels

    def base_cycles(self, generator):
        unseen = set(self.rows)
        result = []
        while unseen:
            start = min(unseen)
            obs = start
            cycle = []
            while obs not in cycle:
                cycle.append(obs)
                obs = observation_step(obs,generator)
            require(obs == start, "BASE_CYCLE", "Base map has a tail")
            unseen -= set(cycle)
            endpoint,permutation = self.phase_transport(start,len(cycle),generator)
            result.append({"observations": [list(x) for x in cycle], "length": len(cycle),
                           "primitive": self.rows[start]["primitive"], "phase_size": len(permutation),
                           "holonomy": permutation, "holonomy_cycles": permutation_lengths(permutation)})
        return result


def permutation_lengths(permutation):
    unseen = set(range(len(permutation)))
    lengths = []
    while unseen:
        start = min(unseen); current = start; count = 0
        while current in unseen:
            unseen.remove(current); count += 1; current = permutation[current]
        require(current == start, "NOT_PERMUTATION", "Phase mapping has a tail")
        lengths.append(count)
    return sorted(lengths)


def raw_packet_audit():
    fibres = defaultdict(list)
    for s in all_states(): fibres[observation(s)[:3]].append(s)
    successors = {q: {observation(qa_step(s))[:3] for s in fibre} for q,fibre in fibres.items()}
    primitive = {q:f for q,f in fibres.items() if all(gcd(*s,24)==1 for s in f)}
    refined = {(observation(s)[:3],observation(qa_step(s))[:3]):observation(s) for s in all_states()}
    successor_recovers_E = all(qa_mod(observation(qa_step(s))[1]-observation(s)[0])==observation(s)[3] for s in all_states())
    return {"state_count": 576, "packet_count": len(fibres),
            "fibre_size_distribution": dict(sorted(Counter(map(len,fibres.values())).items())),
            "autonomous_packet_count": sum(len(x)==1 for x in successors.values()),
            "ambiguous_packet_count": sum(len(x)>1 for x in successors.values()),
            "primitive_states": sum(map(len,primitive.values())), "primitive_packets": len(primitive),
            "primitive_states_per_packet": sorted({len(x) for x in primitive.values()}),
            "minimum_primitive_extra_bits": 4,
            "one_successor_refinement_count": len(refined),
            "one_successor_recovers_E": successor_recovers_E,
            "counterexample": [{"state": list(s), "packet": list(observation(s)[:3]),
                                 "next_packet": list(observation(qa_step(s))[:3])} for s in ((24,2),(24,4))]}


def verify_model(model, horizon=240):
    domain = all_states()
    require(len(model.encoder)==576, "ENCODER_COVERAGE", "Missing state")
    rollout_cases = 0
    for generator in ("T","T2"):
        for s in domain:
            lifted = model.encode(s)
            require(model.decode(lifted)==s, "ROUNDTRIP", "Encoder/decoder mismatch")
            actual = s
            for _ in range(horizon):
                actual = qa_step(actual,generator)
                lifted = model.advance(lifted,generator=generator)
                require(lifted==model.encode(actual), "ROLLOUT", "Incorrect intermediate lifted state")
                rollout_cases += 1
            require(model.decode(lifted)==actual, "ROLLOUT", "Wrong final state")
    unit_cases = 0
    for s in domain:
        lifted = model.encode(s)
        for i,r in enumerate(UNITS):
            require(model.scale(lifted,r)==model.encode(scalar(s,r)), "UNIT_ACTION", "Unit action disagreement")
            require(model.advance(model.scale(lifted,r))==model.scale(model.advance(lifted),r),
                    "COMMUTATION", "T does not commute with unit scaling")
            for j,t in enumerate(UNITS):
                require(r*t%24==UNITS[i^j], "UNIT_XOR", "Unit group is not the declared XOR group")
                unit_cases += 1
    primitive_loop_cases = 0
    for obs,row in model.rows.items():
        if row["primitive"]:
            require(model.phase_transport(obs,12,"T")== (obs,[j^6 for j in range(16)]),
                    "WRONG_MONODROMY", "T12 must act as S17, not conjugation")
            require(model.phase_transport(obs,6,"T2")== (obs,[j^6 for j in range(16)]),
                    "WRONG_CLOCK", "T2 uses half as many generator applications")
            require(row["updates"]["C"]["permutation"] == [j^4 for j in range(16)],
                    "WRONG_CONJUGATION", "Conjugation must toggle the 23-unit bit")
            primitive_loop_cases += 16
    cocycle_cases = phase_cases = 0
    for generator in ("T","T2"):
        cache = {(obs,n):model.phase_transport(obs,n,generator) for obs in model.rows for n in range(49)}
        for obs,row in model.rows.items():
            for m in range(25):
                middle,first = cache[obs,m]
                for n in range(25):
                    end,second = cache[middle,n]
                    require(cache[obs,m+n] == (end,[second[j] for j in first]),
                            "COCYCLE", "Transport composition failed")
                    cocycle_cases += 1; phase_cases += row["phase_size"]
    for s in domain:
        lifted = model.encode(s)
        require(model.advance(lifted,generator="T2") == model.advance(lifted,2), "WRONG_CLOCK", "T2 is not T composed twice")
        require(model.advance(lifted,12) == model.scale(lifted,17), "WRONG_MONODROMY", "T12 is not S17")
        require(model.advance(lifted,generator="C") == model.scale(lifted,23), "WRONG_CONJUGATION", "C is not S23")
    matrix = ((1,0),(0,1))
    scalar_powers = []
    for n in range(1,25):
        matrix = (matrix[1],tuple((matrix[0][j]+matrix[1][j])%24 for j in range(2)))
        if matrix[0][1]==matrix[1][0]==0 and matrix[0][0]==matrix[1][1]:
            scalar_powers.append([n,matrix[0][0]])
    require(scalar_powers==[[12,17],[24,1]], "SCALAR_POWERS", "Unexpected T scalar powers")
    return {"ok": True, "state_roundtrips": 576, "generator_transition_cases": 1728,
            "intermediate_rollout_cases": rollout_cases, "rollout_horizon": horizon,
            "refined_observations": len(model.rows),
            "refined_fibre_size_distribution": dict(sorted(Counter(r["phase_size"] for r in model.rows.values()).items())),
            "gcd_state_counts": dict(sorted(Counter(gcd(*s,24) for s in domain).items())),
            "primitive_loop_phase_cases": primitive_loop_cases,
            "transport_compositions": cocycle_cases, "transport_label_comparisons": phase_cases,
            "unit_composition_cases": unit_cases,
            "T12_scalar": 17, "conjugation_scalar": 23,
            "scalar_powers_of_T": scalar_powers,
            "conjugation_is_power_of_T": any(r==23 for _,r in scalar_powers),
            "fibre_phase_bits": sorted({r["phase_bits"] for r in model.rows.values()})}


def build_certificate(model=None):
    model = model or PhaseObserver24()
    return {"schema_id": "QA_MOD24_PHASE_OBSERVER_CERT.v1", "created": "2026-11-30", "scope": deepcopy(SCOPE),
            "repository_commit": REPO_COMMIT, "modulus": 24, "residue_encoding": "No-Zero integers 1..24",
            "definitions": {"d":"b+e", "a":"b+2*e", "C":"2*d*e", "F":"a*b", "G":"d*d+e*e", "E":"e*e"},
            "observation_order": ["C","F","G","E"], "generators": deepcopy(CONTRACTS),
            "unit_basis": list(UNIT_BASIS), "unit_bit_order": list(UNITS),
            "raw_packet_audit": raw_packet_audit(),
            "observation_rows": list(model.rows.values()),
            "base_cycles": {g:model.base_cycles(g) for g in ("T","T2")},
            "verification": verify_model(model)}


def canonical_json(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False)


def comparable(value):
    return canonical_json(json.loads(json.dumps(value)))


def validate_certificate(cert):
    def exact(value):
        require(type(value) is not float, "FLOAT_STATE", "Floating point is forbidden")
        if isinstance(value,dict):
            for x in value.values(): exact(x)
        elif isinstance(value,list):
            for x in value: exact(x)
    exact(cert)
    require(cert.get("schema_id")=="QA_MOD24_PHASE_OBSERVER_CERT.v1", "SCHEMA", "Wrong family")
    require(cert["scope"]==SCOPE, "SCOPE", "Unsupported claim")
    require(cert["modulus"]==24 and cert["residue_encoding"]=="No-Zero integers 1..24", "ENCODING", "Wrong modulus or zero convention")
    require(cert["definitions"]=={"d":"b+e","a":"b+2*e","C":"2*d*e","F":"a*b","G":"d*d+e*e","E":"e*e"}, "DEFINITIONS", "Canonical definitions changed")
    require(cert["observation_order"]==["C","F","G","E"], "MISSING_E", "The closed observation must retain E")
    require(cert["generators"]==CONTRACTS, "GENERATOR_CONTRACT", "Generator clock or matrix mismatch")
    require(cert["repository_commit"]==REPO_COMMIT, "SOURCE_VERSION", "Wrong audited source version")
    require(cert["unit_basis"]==list(UNIT_BASIS) and cert["unit_bit_order"]==list(UNITS), "UNIT_BITS", "Wrong unit-bit dictionary")
    require(comparable(cert["raw_packet_audit"])==comparable(raw_packet_audit()), "RAW_PACKET_CLAIM", "Wrong packet autonomy or fibre claim")
    model = PhaseObserver24()
    rows = cert["observation_rows"]
    require(len(rows)==50 and {tuple(r["observation"]) for r in rows}==set(model.rows), "OBSERVATION_COVERAGE", "Need all 50 refined observations")
    row_map = {tuple(r["observation"]):r for r in rows}
    for obs,row in row_map.items():
        expected = model.rows[obs]
        require(row["phase_size"]==expected["phase_size"] and row["phase_bits"]==expected["phase_bits"], "PHASE_CAPACITY", "Insufficient or wrong fibre capacity")
        require(row["states_by_phase"]==expected["states_by_phase"] and row["chart"]==expected["chart"] and
                row["representatives"]==expected["representatives"] and row["primitive"] is expected["primitive"],
                "PHASE_CHART", "State chart does not implement the declared labelling")
        require(row["unit_permutations"]==expected["unit_permutations"] and
                all(type(j) is int for p in row["unit_permutations"] for j in p), "UNIT_ACTION", "Incorrect unit action")
        for generator in GENERATORS:
            update = row["updates"][generator]
            target = tuple(update["next_observation"])
            require(target == observation_step(obs,generator) and target in row_map, "OBSERVATION_UPDATE", "Wrong observable update")
            target_states = row_map[target]["states_by_phase"]
            permutation = update["permutation"]
            require(all(type(j) is int for j in permutation) and sorted(permutation)==list(range(row["phase_size"])), "PHASE_PERMUTATION", "Phase update must be a permutation")
            for j,state in enumerate(row["states_by_phase"]):
                require(tuple(target_states[permutation[j]])==qa_step(tuple(state),generator),
                        "LIFT_TRANSITION", "Phase update does not reproduce tuple dynamics")
                if row["primitive"]:
                    parameters=update["affine"]
                    require(set(parameters)=={"branch_xor","unit_xor","branch_shear"} and
                            all(type(x) is int for x in parameters.values()) and
                            parameters["branch_xor"] in (0,1) and
                            0 <= parameters["unit_xor"] <= 7 and 0 <= parameters["branch_shear"] <= 7,
                            "AFFINE_UPDATE", "Affine phase parameters have invalid types or ranges")
                    require(affine_label(j,update["affine"])==permutation[j], "AFFINE_UPDATE", "Incorrect four-bit affine update")
        require(row==expected, "ROW_FIELDS", "Unexpected or unsupported row fields")
    require(comparable(cert["base_cycles"])==comparable({g:model.base_cycles(g) for g in ("T","T2")}), "HOLONOMY", "Wrong base cycles or loop permutations")
    require(comparable(cert["verification"])==comparable(verify_model(model)), "VERIFICATION_CLAIM", "Wrong replay totals or state claim")
    expected_keys = {"schema_id","created","scope","repository_commit","modulus","residue_encoding","definitions","observation_order","generators","unit_basis","unit_bit_order","raw_packet_audit","observation_rows","base_cycles","verification"}
    require(set(cert)==expected_keys, "SCHEMA", "Unexpected certificate fields")
    return {"ok":True,"schema_id":cert["schema_id"],"states":576,"raw_packets":40,"closed_observations":50,
            "primitive_states":384,"primitive_phase_values":16,"T12_scalar":17,"conjugation_scalar":23}


def write_json(path,value):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True,ensure_ascii=False)+"\n")


def make_negative_fixtures(root,cert):
    cases=[]
    def case(name,code,mutate):
        bad=deepcopy(cert); mutate(bad); filename=name+".json"; write_json(root/filename,bad)
        cases.append({"file":filename,"expected_error":code})
    primitive_index=next(i for i,r in enumerate(cert["observation_rows"]) if r["primitive"])
    case("wrong_clock","GENERATOR_CONTRACT",lambda c:c["generators"]["T2"].update(canonical_steps=1))
    case("zero_encoding","ENCODING",lambda c:c.update(residue_encoding="zero residues 0..23"))
    case("wrong_F","DEFINITIONS",lambda c:c["definitions"].update(F="2*d*e"))
    case("missing_E","MISSING_E",lambda c:c.update(observation_order=["C","F","G"]))
    case("one_bit_phase","PHASE_CAPACITY",lambda c:c["observation_rows"][primitive_index].update(phase_size=2,phase_bits=1))
    case("frozen_phase","LIFT_TRANSITION",lambda c:[r["updates"]["T"].update(permutation=list(range(r["phase_size"]))) for r in c["observation_rows"]])
    case("non_permutation","PHASE_PERMUTATION",lambda c:c["observation_rows"][primitive_index]["updates"]["T"].update(permutation=[0]*16))
    case("wrong_affine","AFFINE_UPDATE",lambda c:c["observation_rows"][primitive_index]["updates"]["T"]["affine"].update(unit_xor=c["observation_rows"][primitive_index]["updates"]["T"]["affine"]["unit_xor"]^1))
    case("global_packet_closure","RAW_PACKET_CLAIM",lambda c:c["raw_packet_audit"].update(ambiguous_packet_count=0))
    case("conjugation_as_half_period","VERIFICATION_CLAIM",lambda c:c["verification"].update(T12_scalar=23))
    case("wrong_unit_dictionary","UNIT_BITS",lambda c:c["unit_bit_order"].__setitem__(6,23))
    case("missing_nonprimitive","OBSERVATION_COVERAGE",lambda c:c["observation_rows"].pop())
    case("floating_point","FLOAT_STATE",lambda c:c["observation_rows"][0]["states_by_phase"][0].__setitem__(0,1.0))
    case("claimed_measurements","SCOPE",lambda c:c["scope"].update(measurement_benchmark=True))
    write_json(root/"expected_rejections.json",cases)


def replay(root):
    cert=json.loads((root/"certificates/mod24_phase_observer.json").read_text())
    positive=validate_certificate(cert)
    cases=json.loads((root/"negative_fixtures/expected_rejections.json").read_text())
    results=[]
    for case in cases:
        candidate=json.loads((root/"negative_fixtures"/case["file"]).read_text())
        try: validate_certificate(candidate); observed="ACCEPTED"
        except CertificateError as error: observed=error.code
        require(observed==case["expected_error"],"NEGATIVE_FAILURE",case["file"]+": "+observed)
        results.append({**case,"observed_error":observed,"ok":True})
    return {"ok":True,"positive":positive,"negative_fixture_count":len(results),"negative_fixtures":results}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("build","verify","replay","demo"),nargs="?",default="replay")
    parser.add_argument("path",type=Path,nargs="?",default=Path(__file__).resolve().parent)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    try:
        if args.self_test:
            result=replay(args.path)
        elif args.command=="build":
            cert=build_certificate(); validate_certificate(cert)
            write_json(args.path/"certificates/mod24_phase_observer.json",cert)
            make_negative_fixtures(args.path/"negative_fixtures",cert)
            result=replay(args.path); write_json(args.path/"results/replay_results.json",result)
        elif args.command=="verify": result=validate_certificate(json.loads(args.path.read_text()))
        elif args.command=="demo":
            model=PhaseObserver24(); initial=(1,2); lifted=model.encode(initial)
            result={"ok":True,"initial_pair":initial,"initial_lift":{"observation":lifted.observation,"phase":lifted.phase},
                    "after_T12":model.decode(model.advance(lifted,12)),"after_T2_six_times":model.decode(model.advance(lifted,6,generator="T2")),
                    "conjugate":model.decode(model.advance(lifted,generator="C")),"after_T24":model.decode(model.advance(lifted,24))}
        else: result=replay(args.path)
        print(json.dumps(result,sort_keys=True)); return 0
    except CertificateError as error:
        print(json.dumps({"ok":False,"error":error.code,"message":str(error),"fail_type":error.code,"invariant_diff":{"check":error.code,"detail":str(error)},"barrier":"Certificate violates the declared finite observer contract"})); return 1
    except (KeyError,TypeError,ValueError,IndexError,AttributeError) as error:
        print(json.dumps({"ok":False,"error":"MALFORMED_CERTIFICATE","message":str(error),"fail_type":"MALFORMED_CERTIFICATE","invariant_diff":{"detail":str(error)},"barrier":"Certificate cannot be parsed under the declared schema"})); return 1


if __name__=="__main__": sys.exit(main())
