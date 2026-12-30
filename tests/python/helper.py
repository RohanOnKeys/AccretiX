#  Copyright (c) 2026 TheHPXProject
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

FACTOR = 1


class Pair:
    def __init__(self, a, b):
        self.a = a
        self.b = b

    def product(self):
        return self.a * self.b
