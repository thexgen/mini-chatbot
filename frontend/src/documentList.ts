export type DocumentItem = {
  id: string;
  name: string;
  status: string;
  uploaded_at: string;
};

export function prependUniqueDocument(
  documents: DocumentItem[],
  document: DocumentItem,
): DocumentItem[] {
  return [document, ...documents.filter((item) => item.id !== document.id)];
}

export function replaceDocumentById(
  documents: DocumentItem[],
  document: DocumentItem,
): DocumentItem[] {
  return documents.map((item) => (item.id === document.id ? document : item));
}
