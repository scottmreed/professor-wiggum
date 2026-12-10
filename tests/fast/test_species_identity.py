from collections import Counter

from mechanistic_agent.species_identity import contains, count, fragments, species_key


def test_radical_tag_does_not_change_the_key():
    assert species_key("COC1=C[CH-][CH]C(CCN)=C1 |^1:5|") == species_key("COC1=C[CH-][CH]C(CCN)=C1")
    assert species_key("C[CH]C |^1:1|") == species_key("C[CH]C")


def test_radical_and_closed_shell_keys_differ():
    assert species_key("C[CH]C") != species_key("CCC")


def test_mapped_and_unmapped_share_a_key():
    assert species_key("[CH3:1][OH:2]") == species_key("CO")


def test_salt_counts_as_its_ions():
    li, bh4 = species_key("[Li+]"), species_key("[BH4-]")
    assert fragments(["[BH4-].[Li+]", "[Li+]"]) == Counter({bh4: 1, li: 2})
    assert contains(["[BH4-].[Li+]"], "[BH4-]")
    assert contains(["[BH4-]", "[Li+]"], "[BH4-].[Li+]")


def test_copies_are_counted():
    assert count(["[Li+]", "[BH4-].[Li+]"], "[Li+]") == 2
    assert not contains(["[Li+]"], "[Li+].[Li+]")
    assert count(["CCO"], "CO") == 0


def test_unparseable_is_none_and_never_contained():
    assert species_key("not a smiles") is None
    assert fragments(["CCO", "not a smiles"]) is None
    assert not contains(["CCO", "not a smiles"], "CCO")
