import os
import sys

# env root holds the `generator` package (server-side oracle apparatus)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
