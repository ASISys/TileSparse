# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Add a new task:

TASK_NAME: {
    'metric_fn': the metric function with input (predictions: [str], references: [[str]]) to compute score.
}
"""

import re


def string_match_part(preds: list[str], refs: list[list[str]]):
    # ref 中的任意一项出现在 pred 字符串中，则计 1.0 分。
    score = (
        sum(
            [
                max([1.0 if r.lower() in pred.lower() else 0.0 for r in ref])
                for pred, ref in zip(preds, refs)
            ]
        )
        / len(preds)
        * 100
    )
    return round(score, 2)


def string_match_all(preds: list[str], refs: list[list[str]]):
    # ref 中的每一项出现在 pred 字符串中，则计一部分的分。
    score = (
        sum(
            [
                sum([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) / len(ref)
                for pred, ref in zip(preds, refs)
            ]
        )
        / len(preds)
        * 100
    )
    return round(score, 2)


def single_string_match_part(pred: str, ref: list[str]):
    # ref 中的任意一项出现在 pred 字符串中，则计 1.0 分。
    score = max([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) * 100
    return round(score, 2)


def single_string_match_all(pred: str, ref: list[str]):
    # ref 中的每一项出现在 pred 字符串中，则计一部分的分。
    score = (
        sum([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) / len(ref) * 100
    )
    return round(score, 2)


TASKS = {
    "niah": {
        "metric_fn": single_string_match_all,
    },
    "vt": {
        "metric_fn": single_string_match_all,
    },
    "cwe": {
        "metric_fn": single_string_match_all,
    },
    "fwe": {
        "metric_fn": single_string_match_all,
    },
    "qa": {
        "metric_fn": single_string_match_part,
    },
}


def postprocess_output(predict_str: str):

    predict_str = predict_str.strip()

    # Remove all non-printable characters
    np_pattern = re.compile(r"[\x00-\x1f]")
    predict_str = np_pattern.sub("\n", predict_str).strip()

    return predict_str


def score(task_name: str, pred: str, ref: list[str]) -> float:
    pred = postprocess_output(pred)
    task_name = task_name.split("_")[0]
    return TASKS[task_name]["metric_fn"](pred, ref)
