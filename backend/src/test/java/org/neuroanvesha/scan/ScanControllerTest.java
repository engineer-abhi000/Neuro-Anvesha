package org.neuroanvesha.scan;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.mock.web.MockMultipartFile;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

@WebMvcTest(ScanController.class)
class ScanControllerTest {
    @Autowired MockMvc mvc;
    @MockitoBean ScanService service;

    @Test void rejectsUnsupportedModality() throws Exception {
        MockMultipartFile file = new MockMultipartFile("file", "scan.png", "image/png", new byte[]{1,2,3});
        mvc.perform(multipart("/scans").file(file).param("modality", "PET"))
            .andExpect(status().isBadRequest()).andExpect(jsonPath("$.error.code").value("VALIDATION_ERROR"));
    }
}
