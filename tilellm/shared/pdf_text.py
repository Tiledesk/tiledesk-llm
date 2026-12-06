"""Testo per pagina di un PDF con pypdfium2 (Apache/BSD).

Sostituisce PyMuPDF (AGPL-3.0, incompatibile con la licenza MIT di tilellm): stessa velocità
sull'estrazione del testo (misurata su 1.643 pagine reali: 4,5 s contro 4,4 s).
"""

import threading
from typing import List, Union

import pypdfium2 as pdfium

# PDFium non è thread-safe (nemmeno su documenti diversi) e pypdfium2 rilascia il GIL a ogni chiamata:
# senza lock, thread concorrenti mandano in crash il processo o restituiscono testo sbagliato.
# Stesso lock di docling quando è installato, così si serializzano anche le sue chiamate a PDFium.
# Non è rientrante: mai prenderlo due volte nello stesso thread.
try:
    from docling.utils.locks import pypdfium2_lock as PDFIUM_LOCK
except ImportError:  # pragma: no cover - docling è un extra
    PDFIUM_LOCK = threading.Lock()


def page_texts(source: Union[str, bytes]) -> List[str]:
    """Testo di ogni pagina, nell'ordine; fine riga normalizzati a '\\n' (PDFium usa '\\r\\n').

    Bloccante e serializzata da PDFIUM_LOCK: dal codice async chiamarla con asyncio.to_thread.
    """
    with PDFIUM_LOCK:
        doc = pdfium.PdfDocument(source)
        try:
            texts = []
            for i in range(len(doc)):
                page = doc[i]
                textpage = page.get_textpage()
                try:
                    texts.append(textpage.get_text_range().replace("\r\n", "\n").replace("\r", "\n"))
                finally:
                    textpage.close()
                    page.close()
            return texts
        finally:
            doc.close()
