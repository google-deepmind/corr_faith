# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Methods for getting sets of words from wordnet.

These are useful when we want to select random words with high diversity.
"""

import functools
from typing import Mapping
from nltk.corpus import wordnet as wn
import spacy


@functools.cache
def get_wordnet_words_by_part_of_speech(
    parts_of_speech=(wn.NOUN, wn.VERB, wn.ADJ, wn.ADV),
    only_alphabetic=False,
    only_alphanumeric=False,
) -> Mapping[str, frozenset[str]]:
  """Returns a mapping from part of speech to a list of words."""
  words_by_part_of_speech = dict()
  for pos in parts_of_speech:
    pos_synsets = list(wn.all_synsets(pos=pos, lang="eng"))
    words = [
        lemma.name() for synset in pos_synsets for lemma in synset.lemmas()  # pylint: disable=g-complex-comprehension
    ]
    if only_alphabetic:
      words = [word for word in words if word.isalpha()]
    if only_alphanumeric:
      words = [word for word in words if word.isalnum()]
    words_by_part_of_speech[pos] = frozenset(words)
  return words_by_part_of_speech


@functools.cache
def get_spacy_nlp(name="en_core_web_lg") -> spacy.Language:
  """Returns a spacy Language object, with caching."""
  return spacy.load(name)
