package org.neuroanvesha.scan;

import java.io.IOException;
import java.nio.file.*;
import java.util.UUID;
import org.neuroanvesha.api.ApiException;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

record StoredMri(String key, String mimeType) {}
@Service
public class MriStorageService {
    private final Path root;
    MriStorageService(@Value("${neuroanvesha.storage.root}") String root) { this.root = Path.of(root).toAbsolutePath().normalize(); }
    StoredMri store(MultipartFile file) {
        if (file == null || file.isEmpty()) throw ApiException.badRequest("An MRI file is required.");
        if (file.getSize() > 100L * 1024 * 1024) throw new ApiException(org.springframework.http.HttpStatus.PAYLOAD_TOO_LARGE,"FILE_TOO_LARGE","MRI uploads must not exceed 100 MB.");
        try {
            byte[] bytes = file.getBytes(); String mime = detect(bytes, file.getOriginalFilename());
            String extension = switch (mime) { case "image/jpeg" -> ".jpg"; case "image/png" -> ".png"; default -> ".dcm"; };
            String key = UUID.randomUUID() + extension;
            Files.createDirectories(root); Files.write(root.resolve(key), bytes, StandardOpenOption.CREATE_NEW);
            return new StoredMri(key, mime);
        } catch (IOException ex) { throw new ApiException(org.springframework.http.HttpStatus.INTERNAL_SERVER_ERROR,"STORAGE_ERROR","MRI file could not be stored."); }
    }
    private String detect(byte[] b, String filename) {
        boolean jpeg = b.length >= 3 && (b[0]&255)==0xff && (b[1]&255)==0xd8 && (b[2]&255)==0xff;
        boolean png = b.length >= 8 && (b[0]&255)==0x89 && b[1]==0x50 && b[2]==0x4e && b[3]==0x47 && b[4]==0x0d && b[5]==0x0a && b[6]==0x1a && b[7]==0x0a;
        boolean dicom = b.length >= 132 && b[128]=='D' && b[129]=='I' && b[130]=='C' && b[131]=='M';
        if (jpeg) return "image/jpeg"; if (png) return "image/png"; if (dicom) return "application/dicom";
        throw ApiException.badRequest("The uploaded content is not a supported JPEG, PNG, or DICOM MRI file.");
    }
    void delete(String key) { try { Files.deleteIfExists(root.resolve(key).normalize()); } catch(IOException ignored) { } }
    Path resolve(String key) { Path path=root.resolve(key).normalize(); if (!path.startsWith(root)) throw ApiException.badRequest("Invalid storage reference."); return path; }
    public byte[] read(String key) throws IOException { return Files.readAllBytes(resolve(key)); }
}
