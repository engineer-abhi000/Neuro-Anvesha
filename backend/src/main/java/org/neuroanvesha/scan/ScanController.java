package org.neuroanvesha.scan;

import jakarta.validation.constraints.Pattern;
import java.time.Instant;
import java.time.LocalDate;
import java.util.*;
import org.neuroanvesha.api.ApiException;
import org.springframework.dao.DataAccessException;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

record ScanResponse(UUID id, String displayName, UUID patientId, String modality, LocalDate scanDate, String mimeType, Instant createdAt) {}
record ScanListResponse(List<ScanResponse> items, String nextCursor) {}
@RestController
@org.springframework.validation.annotation.Validated
class ScanController {
    private final ScanService service;
    ScanController(ScanService service) { this.service=service; }
    @PostMapping(path={"/scans","/studies"},consumes="multipart/form-data")
    ScanResponse create(@RequestPart("file") MultipartFile file, @RequestParam(defaultValue="MRI") @Pattern(regexp="MRI|T1|T2|FLAIR") String modality, @RequestParam(required=false) LocalDate scanDate, @RequestParam(required=false) UUID patientId) { return service.create(file,modality,scanDate,patientId); }
    @GetMapping(path={"/scans","/studies"}) ScanListResponse list(@RequestParam(required=false) UUID patientId,@RequestParam(defaultValue="100") int limit) { if(limit<1||limit>500) throw ApiException.badRequest("limit must be between 1 and 500."); return new ScanListResponse(service.list(patientId,limit),null); }
    @GetMapping(path={"/scans/{id}","/studies/{id}"}) ScanResponse get(@PathVariable UUID id) { return service.get(id); }
}
@org.springframework.stereotype.Service
class ScanService {
    private final JdbcTemplate jdbc; private final MriStorageService storage;
    ScanService(JdbcTemplate jdbc,MriStorageService storage){this.jdbc=jdbc;this.storage=storage;}
    @Transactional ScanResponse create(MultipartFile file,String modality,LocalDate date,UUID patientId){
        if(patientId!=null && jdbc.queryForObject("SELECT count(*) FROM patients WHERE id=?",Integer.class,patientId)==0) throw ApiException.notFound("Patient record was not found.");
        StoredMri stored=storage.store(file); UUID id=UUID.randomUUID();
        try { return jdbc.queryForObject("INSERT INTO mri_scans(id,patient_id,original_filename,modality,scan_date,mime_type,storage_key) VALUES (?,?,?,?,?,?,?) RETURNING id,patient_id,modality,scan_date,mime_type,created_at",(rs,n)->new ScanResponse(rs.getObject("id",UUID.class),label(id),(UUID)rs.getObject("patient_id"),rs.getString("modality"),rs.getObject("scan_date",LocalDate.class),rs.getString("mime_type"),rs.getTimestamp("created_at").toInstant()),id,patientId,Objects.requireNonNullElse(file.getOriginalFilename(),"mri-upload"),modality,date,stored.mimeType(),stored.key()); }
        catch(DataAccessException ex){storage.delete(stored.key());throw ex;}
    }
    List<ScanResponse> list(UUID patientId,int limit){
        if(patientId==null)return jdbc.query("SELECT id,patient_id,modality,scan_date,mime_type,created_at FROM mri_scans ORDER BY created_at DESC LIMIT ?",this::map,limit);
        return jdbc.query("SELECT id,patient_id,modality,scan_date,mime_type,created_at FROM mri_scans WHERE patient_id=? ORDER BY created_at DESC LIMIT ?",this::map,patientId,limit);
    }
    ScanResponse get(UUID id){return jdbc.query("SELECT id,patient_id,modality,scan_date,mime_type,created_at FROM mri_scans WHERE id=?",this::map,id).stream().findFirst().orElseThrow(()->ApiException.notFound("MRI scan was not found."));}
    private ScanResponse map(java.sql.ResultSet rs,int n)throws java.sql.SQLException{UUID id=rs.getObject("id",UUID.class);return new ScanResponse(id,label(id),(UUID)rs.getObject("patient_id"),rs.getString("modality"),rs.getObject("scan_date",LocalDate.class),rs.getString("mime_type"),rs.getTimestamp("created_at").toInstant());}
    private String label(UUID id){return "MRI scan "+id.toString().substring(0,8);}
}

