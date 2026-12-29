import pytest

from kyc.matching.normalise import cleaning_version, core_name, normalise_name


@pytest.mark.parametrize(
    ("name", "core"),
    [
        # Forms the first version did not know.
        ("Yacht Management FZE", "yacht management"),
        ("LUBAN SHIP DMCC", "luban ship"),
        ("Холдинг Восток Лтд", "холдинг восток"),
        ("Вестграйнайт Холдингс Лімітед", "вестграйнайт холдингс"),
        ("Alya Marine Sdn Bhd", "alya marine"),
        ("PT Bank Hana", "bank hana"),
        ("ФГУП ЖДН", "ждн"),
        ("Федеральное государственное унитарное предприятие «Радон»", "радон"),
        ("Federal State Unitary Enterprise Radon", "radon"),
        ("Акционерный банк Россия", "банк россия"),
        ("جزیره داس ش.ذ.م.م", "جزیره داس"),
        ("Hold Zártkörűen Működő Részvénytársaság", "hold"),
        # Forms of several words, however they are punctuated.
        ("Transportes Rio S.A. de C.V.", "transportes rio"),
        ("Acuaindustria S. de R.L. de C.V.", "acuaindustria"),
        ("Beloil Polska Sp. z o.o.", "beloil polska"),
        ("Beloil Polska SP Z OO", "beloil polska"),
        ("Romashka spol. s r.o.", "romashka"),
        ("Non-Public Joint Stock Company Radon", "radon"),
        ("Zeaborn GmbH & Co. KG", "zeaborn"),
        ("Smith and Company", "smith"),
        ("Spółka z o.o. Beloil", "beloil"),
        ("Societatea cu răspundere limitată Inkotech", "inkotech"),
        # The English possessive is not a word of its own.
        ("Lord’s Resistance Army", "lord resistance army"),
        ("People's Bank", "people bank"),
        ("Compagnie d'Assurance", "d assurance"),
        # Connecting words go only between two legal words.
        ("Société par actions Belshina", "belshina"),
        ("Società per azioni Vagner", "vagner"),
        ("Gesellschaft mit beschränkter Haftung Radon", "radon"),
        ("Bank of Communications Co., Ltd.", "bank of communications"),
        ("Comercio de Muebles S.A.", "comercio de muebles"),
        # Accents and Turkish capitals.
        ("PayPal S.à r.l.", "paypal"),
        ("PayPal Sàrl", "paypal"),
        ("İstanbul Enerji ANONİM ŞİRKETİ", "istanbul enerji"),
        ("Mastel LTD ŞTİ", "mastel"),
        # Initials join a legal form only when they spell one.
        ("Company A B.V.", "a"),
        ("Vitamin C S.A.", "vitamin c"),
        ("Romashka S. A.", "romashka"),
        ("Toyota U.S.A. Inc", "toyota usa"),
        ("I B M Corp", "ibm"),
        ("J.P. Morgan SE", "jp morgan"),
        # Single letters are names, not legal words.
        ("Z Energy LLC", "z energy"),
        ("ООО С Плюс", "с плюс"),
        # Forms that can also be names stay at the start.
        ("SAL Ship Management", "sal ship management"),
        ("Hodico SAL", "hodico"),
        # Trade words are part of the name.
        ("Azra Dis Ticaret Trading Holding Ltd", "azra dis ticaret trading holding"),
    ],
)
def test_core_name(name: str, core: str) -> None:
    assert core_name(name) == core


@pytest.mark.parametrize("name", ["S.A. de C.V.", "Sp. z o.o.", "FZE", "ФГУП", "S A"])
def test_a_name_with_nothing_else_is_kept(name: str) -> None:
    assert core_name(name) == normalise_name(name, transliterate=False)


@pytest.mark.parametrize("name", ["", "  ", "«»", "a", "de", "2"])
def test_odd_names_do_not_fail(name: str) -> None:
    assert core_name(name) == normalise_name(name, transliterate=False)


def test_the_cleaning_has_a_version() -> None:
    assert cleaning_version() == cleaning_version()
    assert len(cleaning_version()) >= 8
