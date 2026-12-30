"""Reading the web page whose address the owner wrote in a message (``read_url``, OFF by default), for that reply
and a few more.

``fetch`` opens the address, ``text`` takes the readable text out of what came back, ``quote`` says how the model input
shows it, ``links`` which links the reply may show, ``kept`` holds the last page for a few turns.  Nothing in this package
stores anything: a page is in memory only, and a restart ends it.
"""
