package org.neuroanvesha.scan;

import java.io.IOException;
import java.util.UUID;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;

/** Resolves stored scan bytes for internal inference without exposing storage keys in the API. */
@Service
public class ScanInferenceInputService {
    private final JdbcTemplate jdbc;
    private final MriStorageService storage;

    public ScanInferenceInputService(JdbcTemplate jdbc, MriStorageService storage) {
        this.jdbc = jdbc;
        this.storage = storage;
    }

    public StoredScanImage load(UUID scanId) {
        ScanStorageReference reference = jdbc.query(
                "SELECT storage_key,mime_type FROM mri_scans WHERE id=?",
                rs -> rs.next() ? new ScanStorageReference(rs.getString("storage_key"), rs.getString("mime_type")) : null,
                scanId);
        if (reference == null) throw new IllegalArgumentException("MRI scan storage reference was not found.");
        try {
            return new StoredScanImage(storage.read(reference.storageKey()), reference.mimeType());
        } catch (IOException ex) {
            throw new IllegalStateException("Stored MRI image could not be read.", ex);
        }
    }

    private record ScanStorageReference(String storageKey, String mimeType) {}
}

