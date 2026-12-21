"""Sample input for the chunker tests. Line numbers matter, so edit with care."""

import os
from functools import cache

LIMIT = 10


@cache
def load(name):
    return os.environ[name]


class User(dict):
    """A user."""

    role = "admin"

    def __init__(self, name):
        self.name = name

    @property
    def label(
        self,
    ):
        def shout(text):
            return text.upper()

        return shout(self.name)

    def short(self): return self.name[:LIMIT]

    active = True


async def main():
    print(User("ada").label)


if __name__ == "__main__":
    main()
